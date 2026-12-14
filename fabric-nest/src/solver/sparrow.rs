//! Stage 2 V2 (`sparrow.rs`):
//! - Exact rotated-AABB clamped Global Jump (0 boundary loss on every jump into open tails!)
//! - 2-Phase Coarse-to-Fine Continuous Coordinate Descent on `(x, y, theta)` (3-5x higher moves/sec)
//! - Left-Gravity Valid Compaction on `n - 1` layout + Least-Loss Smart Set Insertion (`smart_insert_set`)
//! - Anti-stall worker multi-restarts & no premature stagnation cutoff when utilization < 78%

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::geom::{Aabb, RigidTransform, Vec2};
use crate::model::{RotationPolicy, Shape, Solution};
use crate::solver::loss::LayoutState;
use crate::solver::{
    build_instance, instances_to_solution, instances_violate_gap, translate_instance,
    PlacedInstance, PreparedProblem, STAGE2_SAFE_GAP, STAGE2_SHEET_MARGIN,
};
use crate::verifier::verify_solution;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum WorkerKind {
    StripShrink,
    PeriodicBlock,
    LatticeSeed,
    /// Strict-feasible (`0.0` overlap) Windowed Skyline LNS + Bidirectional Jostle compaction worker.
    JostleLns,
    SmartInSheet,
    /// Localized right-frontier & large-cavity subproblem (freezes clean left crystal bands!).
    TailFrontier,
    FromScratch,
    /// Shortens the valid `n`-set layout (Sparrow compression) for other workers' restarts.
    Compress,
}

struct LevelShared {
    found_valid: AtomicBool,
    global_min_loss_bits: AtomicU64,
    last_significant_drop_ms: AtomicU64,
    near_shrink_ms: AtomicU64,
    best_shrink_len_bits: AtomicU64,
    level_start: Instant,
    hard_deadline: Instant,
    high_util: bool,
    stagnation_window_ms: u64,
    hopeless_min_ms: u64,
    hopeless_window_ms: u64,
    mid_min_ms: u64,
    mid_window_ms: u64,
    stagnation_loss_floor: f64,
    winner: Mutex<Option<(Vec<PlacedInstance>, Solution)>>,
    evals: AtomicU64,
    /// Shortest verified `n_target - 1` layout found by Compress workers this level.
    shortest_prev: Mutex<Option<Vec<PlacedInstance>>>,
    shortest_prev_len_bits: AtomicU64,
    /// Precomputed shortest extended-strip lattice seeds for `n_target` (computed once in parallel per level).
    lattice_seeds: Vec<(f64, Vec<PlacedInstance>)>,
}

impl LevelShared {
    fn new(
        level_start: Instant,
        hard_deadline: Instant,
        pieces_per_set: usize,
        n_target: usize,
        prev_utilization: f64,
    ) -> Self {
        let total_pieces = n_target * pieces_per_set;
        let rem_ms = hard_deadline
            .saturating_duration_since(level_start)
            .as_millis() as u64;
        let next_util = if prev_utilization > 0.0 && n_target >= 2 {
            prev_utilization * (n_target as f64) / ((n_target - 1) as f64)
        } else {
            prev_utilization
        };
        // On sub-80% tests where `+1` set is physically reachable (`next_util <= 0.890`), sustain search
        // across the full allowed soft budget instead of cutting off at 60-88s.
        let window_ms = if prev_utilization > 0.0 && prev_utilization < 0.805 && next_util <= 0.890 {
            ((rem_ms * 96) / 100).max(24_000)
        } else if next_util > 0.0 && next_util <= 0.875 {
            ((rem_ms * 74) / 100).max(if total_pieces > 600 { 30_000 } else { 24_000 })
        } else {
            ((rem_ms * 46) / 100).max(if total_pieces > 600 { 22_000 } else { 16_000 })
        };
        let hopeless_min_ms = ((rem_ms * 20) / 100).clamp(10_000, 18_000);
        let hopeless_window_ms = ((rem_ms * 22) / 100).clamp(9_000, 15_000);
        let mid_min_ms = ((rem_ms * 36) / 100).clamp(18_000, 32_000);
        let mid_window_ms = ((rem_ms * 28) / 100).clamp(14_000, 24_000);
        let loss_floor = 55.0 + 1.5 * (pieces_per_set as f64);

        Self {
            found_valid: AtomicBool::new(false),
            global_min_loss_bits: AtomicU64::new(f64::INFINITY.to_bits()),
            last_significant_drop_ms: AtomicU64::new(0),
            near_shrink_ms: AtomicU64::new(0),
            best_shrink_len_bits: AtomicU64::new(f64::INFINITY.to_bits()),
            level_start,
            hard_deadline,
            high_util: next_util <= 0.915,
            stagnation_window_ms: window_ms,
            hopeless_min_ms,
            hopeless_window_ms,
            mid_min_ms,
            mid_window_ms,
            stagnation_loss_floor: loss_floor,
            winner: Mutex::new(None),
            evals: AtomicU64::new(0),
            shortest_prev: Mutex::new(None),
            shortest_prev_len_bits: AtomicU64::new(f64::INFINITY.to_bits()),
            lattice_seeds: Vec::new(),
        }
    }

    #[inline]
    fn shortest_prev_len(&self) -> f64 {
        f64::from_bits(self.shortest_prev_len_bits.load(Ordering::Relaxed))
    }

    fn publish_shortest_prev(&self, candidate: Vec<PlacedInstance>) -> Option<f64> {
        let cand_len = used_length(&candidate);
        let mut guard = self.shortest_prev.lock().unwrap();
        let accept = match guard.as_ref() {
            None => true,
            Some(cur) => {
                let cur_len = used_length(cur);
                cand_len + 0.05 < cur_len
                    || (cand_len <= cur_len + 1e-3
                        && right_tail_mass(&candidate, cur_len) + 220.0
                            < right_tail_mass(cur, cur_len))
            }
        };
        if accept {
            *guard = Some(candidate);
            self.shortest_prev_len_bits
                .store(cand_len.to_bits(), Ordering::Release);
            Some(cand_len)
        } else {
            None
        }
    }

    #[inline]
    fn should_stop(&self) -> bool {
        if self.found_valid.load(Ordering::Relaxed) {
            return true;
        }
        let now = Instant::now();
        if now >= self.hard_deadline {
            return true;
        }
        let elapsed_ms = now.duration_since(self.level_start).as_millis() as u64;
        let cur_min = f64::from_bits(self.global_min_loss_bits.load(Ordering::Relaxed));
        // Never early-stop when a solution is within reach
        if cur_min < self.stagnation_loss_floor * 1.5 {
            return false;
        }
        // Guard near-feasible or actively compressing StripShrink workers
        let shrink_ms = self.near_shrink_ms.load(Ordering::Relaxed);
        if shrink_ms > 0 && elapsed_ms.saturating_sub(shrink_ms) < 8_500 {
            return false;
        }
        let last_drop = self.last_significant_drop_ms.load(Ordering::Relaxed);
        let since_drop = elapsed_ms.saturating_sub(last_drop);
        if self.high_util {
            elapsed_ms >= self.stagnation_window_ms && since_drop >= self.stagnation_window_ms
        } else if cur_min > self.stagnation_loss_floor * 3.5 {
            // Below 78% utilization, stop quickly when hopelessly stalled far above loss_floor
            elapsed_ms >= self.hopeless_min_ms && since_drop >= self.hopeless_window_ms
        } else {
            // Mid-loss stalled tier (1.5x..3.5x loss_floor): protect tie-break time on 105s runs
            elapsed_ms >= self.mid_min_ms && since_drop >= self.mid_window_ms
        }
    }

    #[inline]
    fn report_near_shrink(&self) {
        let ms = Instant::now()
            .duration_since(self.level_start)
            .as_millis() as u64;
        self.near_shrink_ms.store(ms.max(1), Ordering::Relaxed);
    }

    #[inline]
    fn report_shrink_progress(&self, valid_len: f64, sheet_l: f64) {
        if !valid_len.is_finite() || valid_len > sheet_l * 1.18 {
            return;
        }
        let mut prev_bits = self.best_shrink_len_bits.load(Ordering::Relaxed);
        loop {
            let prev = f64::from_bits(prev_bits);
            if valid_len >= prev - 4.0 {
                break;
            }
            match self.best_shrink_len_bits.compare_exchange_weak(
                prev_bits,
                valid_len.to_bits(),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.report_near_shrink();
                    break;
                }
                Err(actual) => prev_bits = actual,
            }
        }
    }

    #[inline]
    fn report_loss(&self, raw_loss: f64) {
        if !raw_loss.is_finite() {
            return;
        }
        let mut prev_bits = self.global_min_loss_bits.load(Ordering::Relaxed);
        loop {
            let prev = f64::from_bits(prev_bits);
            if raw_loss >= prev {
                break;
            }
            match self.global_min_loss_bits.compare_exchange_weak(
                prev_bits,
                raw_loss.to_bits(),
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    if !prev.is_finite() || raw_loss < prev * 0.985 - 0.05 {
                        let ms = Instant::now()
                            .duration_since(self.level_start)
                            .as_millis() as u64;
                        self.last_significant_drop_ms.store(ms, Ordering::Relaxed);
                    }
                    break;
                }
                Err(actual) => prev_bits = actual,
            }
        }
    }

    #[inline]
    fn flush_evals(&self, state: &mut LayoutState) {
        self.evals.fetch_add(state.evals, Ordering::Relaxed);
        state.evals = 0;
    }

    fn try_publish_valid(
        &self,
        prep: &PreparedProblem,
        instances: &[PlacedInstance],
        n_target: usize,
    ) -> bool {
        if self.found_valid.load(Ordering::Relaxed) {
            return true;
        }
        let sol = instances_to_solution(prep, instances);
        let rep = verify_solution(&prep.problem, &sol);
        if rep.valid && rep.n == n_target {
            let mut guard = self.winner.lock().unwrap();
            if guard.is_none() {
                *guard = Some((instances.to_vec(), sol));
                self.found_valid.store(true, Ordering::Release);
            }
            true
        } else {
            false
        }
    }
}

/// Computes exact valid pivot `[min_x, max_x, min_y, max_y]` for `spec_idx` rotated by `theta` around `pp.pivot`
/// so that the rotated piece lies 100% inside `[margin, active_length - margin] x [margin, W - margin]` (`boundary_loss == 0`).
#[inline]
fn valid_pivot_bounds(
    prep: &PreparedProblem,
    spec_idx: usize,
    theta: f64,
    active_length: f64,
) -> Option<(f64, f64, f64, f64)> {
    let margin = STAGE2_SHEET_MARGIN + 2e-4;
    let w = prep.problem.width;
    let pp = &prep.pieces[spec_idx];

    let zero_aabb = match &prep.problem.pieces[spec_idx].shape {
        Shape::Circle { radius } => Aabb::from_circle(Vec2::ZERO, *radius),
        Shape::Polygon { .. } => {
            let (sin, cos) = theta.sin_cos();
            let piv = pp.pivot;
            let mut min_x = f64::INFINITY;
            let mut max_x = f64::NEG_INFINITY;
            let mut min_y = f64::INFINITY;
            let mut max_y = f64::NEG_INFINITY;
            for &v in &pp.clean_poly {
                let dx = v.x - piv.x;
                let dy = v.y - piv.y;
                let rx = cos * dx - sin * dy;
                let ry = sin * dx + cos * dy;
                if rx < min_x { min_x = rx; }
                if rx > max_x { max_x = rx; }
                if ry < min_y { min_y = ry; }
                if ry > max_y { max_y = ry; }
            }
            Aabb {
                min_x,
                min_y,
                max_x,
                max_y,
            }
        }
    };

    let lo_x = -zero_aabb.min_x + margin;
    let hi_x = active_length - zero_aabb.max_x - margin;
    let lo_y = -zero_aabb.min_y + margin;
    let hi_y = w - zero_aabb.max_y - margin;
    if lo_x > hi_x || lo_y > hi_y {
        None
    } else {
        Some((lo_x, hi_x, lo_y, hi_y))
    }
}

/// Fast valid Left-Gravity Compaction + Right-Tail Cavity Evacuation (`loss == 0.0` preserved at every move!):
/// Pass 0 lifts tiny interior crumbs blocking large holes, teleports rightmost tail pieces across walls
/// into interior cavities (trying 90-deg / hull rotations), and restores all crumbs cleanly.
/// Pass 1 slides every piece leftward (`-x`), toward nearest `y`-wall, and tucks `-x` again.
/// Pass 2 tries micro-rotations (`+-2.0 deg, +-5.0 deg`) paired with `-x` slide to free trapped diagonal slack.
pub fn compact_valid_layout_left(
    prep: &PreparedProblem,
    base: &[PlacedInstance],
    deadline: Instant,
) -> Vec<PlacedInstance> {
    if base.is_empty() || Instant::now() >= deadline {
        return base.to_vec();
    }
    let sheet_l = prep.problem.length;
    let sheet_w = prep.problem.width;
    let mut state = LayoutState::new(prep, base.to_vec(), sheet_l);
    if state.total_raw_loss > 1e-12 {
        return base.to_vec();
    }

    // Pass 0: Zero-Loss Right-Tail Cavity Evacuation (teleports rightmost pieces over walls into left cavities)
    if state.instances.len() >= 10 && Instant::now() + Duration::from_millis(30) < deadline {
        let evac_deadline = (Instant::now() + Duration::from_millis(85)).min(deadline);
        evacuate_right_tail_zero_loss(prep, &mut state, evac_deadline);
    }

    let mut order: Vec<usize> = (0..state.instances.len()).collect();
    order.sort_by(|&a, &b| {
        state.instances[a]
            .aabb
            .min_x
            .partial_cmp(&state.instances[b].aabb.min_x)
            .unwrap()
    });

    for &idx in &order {
        if Instant::now() >= deadline {
            break;
        }
        let spec_idx = state.instances[idx].spec_idx;
        let pp = &prep.pieces[spec_idx];
        let theta = state.instances[idx].tf.theta;
        let Some((lo_x, hi_x, lo_y, hi_y)) = valid_pivot_bounds(prep, spec_idx, theta, sheet_l)
        else {
            continue;
        };

        let mut piv = current_world_pivot(prep, &state.instances[idx]);

        // 1. Coarse + binary slide leftward (-x) with early-exit cutoff on first touching neighbor
        let mut cur_x = piv.x;
        let mut probe_step = 240.0_f64;
        while probe_step >= 15.0 {
            let try_x = (cur_x - probe_step).max(lo_x);
            if try_x < cur_x - 1e-3 {
                let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(try_x, piv.y));
                if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                    cur_x = try_x;
                    continue;
                }
            }
            probe_step *= 0.5;
        }
        let mut bad_x = (cur_x - 16.0).max(lo_x);
        for _ in 0..6 {
            let mid_x = 0.5 * (bad_x + cur_x);
            let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(mid_x, piv.y));
            if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                cur_x = mid_x;
            } else {
                bad_x = mid_x;
            }
        }
        piv.x = cur_x.clamp(lo_x, hi_x);

        // 2. Slide vertically toward nearer top/bottom wall
        let target_y = if piv.y < sheet_w * 0.5 {
            (piv.y - 60.0).max(lo_y)
        } else {
            (piv.y + 60.0).min(hi_y)
        };
        let mut cur_y = piv.y;
        let mut bad_y = target_y;
        let tf_ty = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(piv.x, target_y));
        if state.eval_piece_at_bounded(prep, idx, tf_ty, 1e-12).is_some() {
            cur_y = target_y;
        } else {
            for _ in 0..5 {
                let mid_y = 0.5 * (cur_y + bad_y);
                let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(piv.x, mid_y));
                if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                    cur_y = mid_y;
                } else {
                    bad_y = mid_y;
                }
            }
        }
        piv.y = cur_y.clamp(lo_y, hi_y);

        // 3. Final leftward pocket tuck (-x up to 24 mm)
        let mut bad_x2 = (piv.x - 24.0).max(lo_x);
        for _ in 0..5 {
            let mid_x = 0.5 * (bad_x2 + piv.x);
            let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(mid_x, piv.y));
            if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                piv.x = mid_x;
            } else {
                bad_x2 = mid_x;
            }
        }

        let final_tf = RigidTransform::around_pivot(theta, pp.pivot, piv);
        if state
            .eval_piece_at_bounded(prep, idx, final_tf, 1e-12)
            .is_some()
        {
            state.move_piece(prep, idx, final_tf);
        }
    }

    // Pass 2: Lightweight micro-rotation + leftward slide (`[-5.0, -2.0, +2.0, +5.0]` deg), unlocked up to 1,100 pieces
    if matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous)
        && state.instances.len() <= 1100
        && Instant::now() + Duration::from_millis(55) < deadline
    {
        let p2_deadline = (Instant::now() + Duration::from_millis(95)).min(deadline);
        order.sort_by(|&a, &b| {
            state.instances[a]
                .aabb
                .min_x
                .partial_cmp(&state.instances[b].aabb.min_x)
                .unwrap()
        });
        const MICRO_DELTAS_DEG: [f64; 4] = [-5.0, -2.0, 2.0, 5.0];
        for &idx in &order {
            if Instant::now() >= p2_deadline {
                break;
            }
            let spec_idx = state.instances[idx].spec_idx;
            let pp = &prep.pieces[spec_idx];
            if pp.candidate_angles.len() <= 1 {
                continue;
            }
            let base_theta = state.instances[idx].tf.theta;
            let base_piv = current_world_pivot(prep, &state.instances[idx]);
            let mut best_max_x = state.instances[idx].aabb.max_x;
            let mut best_tf: Option<RigidTransform> = None;

            for &deg in &MICRO_DELTAS_DEG {
                let try_theta =
                    (base_theta + deg.to_radians()).rem_euclid(std::f64::consts::TAU);
                let Some((lo_x, hi_x, lo_y, hi_y)) =
                    valid_pivot_bounds(prep, spec_idx, try_theta, sheet_l)
                else {
                    continue;
                };
                let cy = base_piv.y.clamp(lo_y, hi_y);
                let start_x = base_piv.x.clamp(lo_x, hi_x);
                let tf0 = RigidTransform::around_pivot(try_theta, pp.pivot, Vec2::new(start_x, cy));
                let mut hi = if state.eval_piece_at_bounded(prep, idx, tf0, 1e-12).is_some() {
                    start_x
                } else {
                    // Slight +x nudge (<= 4 mm) can unlock a steep -x diagonal slide
                    let nx = (start_x + 4.0).min(hi_x);
                    let tfn = RigidTransform::around_pivot(try_theta, pp.pivot, Vec2::new(nx, cy));
                    if state.eval_piece_at_bounded(prep, idx, tfn, 1e-12).is_some() {
                        nx
                    } else {
                        continue;
                    }
                };
                let mut lo = (hi - 56.0).max(lo_x);
                let tf_lo = RigidTransform::around_pivot(try_theta, pp.pivot, Vec2::new(lo, cy));
                if state.eval_piece_at_bounded(prep, idx, tf_lo, 1e-12).is_some() {
                    hi = lo;
                } else {
                    for _ in 0..5 {
                        let mid = 0.5 * (lo + hi);
                        let tfm =
                            RigidTransform::around_pivot(try_theta, pp.pivot, Vec2::new(mid, cy));
                        if state.eval_piece_at_bounded(prep, idx, tfm, 1e-12).is_some() {
                            hi = mid;
                        } else {
                            lo = mid;
                        }
                    }
                }
                let cand_tf = RigidTransform::around_pivot(try_theta, pp.pivot, Vec2::new(hi, cy));
                let cand_max_x = pp
                    .clean_poly
                    .iter()
                    .map(|&v| cand_tf.apply(v).x)
                    .fold(f64::NEG_INFINITY, f64::max);
                if cand_max_x + 0.35 < best_max_x {
                    best_max_x = cand_max_x;
                    best_tf = Some(cand_tf);
                }
            }
            if let Some(tf) = best_tf {
                if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                    state.move_piece(prep, idx, tf);
                }
            }
        }
    }

    state.instances
}

/// Settles a valid (`loss == 0.0`) placement tightly into the corner of its cavity (`-x -> +-y -> -x`).
fn settle_zero_loss_in_cavity(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    idx: usize,
    theta: f64,
    start_piv: Vec2,
    bounds: (f64, f64, f64, f64),
) -> RigidTransform {
    let (lo_x, hi_x, lo_y, hi_y) = bounds;
    let pp = &prep.pieces[state.instances[idx].spec_idx];
    let sheet_w = prep.problem.width;
    let mut piv = Vec2::new(start_piv.x.clamp(lo_x, hi_x), start_piv.y.clamp(lo_y, hi_y));

    for step in [32.0_f64, 12.0, 4.0, 1.2] {
        let tx = (piv.x - step).max(lo_x);
        if tx < piv.x - 1e-4 {
            let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(tx, piv.y));
            if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                piv.x = tx;
            }
        }
    }
    let y_sign = if piv.y < sheet_w * 0.5 { -1.0 } else { 1.0 };
    for step in [28.0_f64, 10.0, 3.0] {
        let ty = (piv.y + y_sign * step).clamp(lo_y, hi_y);
        if (ty - piv.y).abs() > 1e-4 {
            let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(piv.x, ty));
            if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                piv.y = ty;
            }
        }
    }
    for step in [16.0_f64, 5.0, 1.2] {
        let tx = (piv.x - step).max(lo_x);
        if tx < piv.x - 1e-4 {
            let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(tx, piv.y));
            if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                piv.x = tx;
            }
        }
    }
    RigidTransform::around_pivot(theta, pp.pivot, piv)
}

/// Teleports rightmost tail pieces across blocking columns directly into open interior cavities (`loss == 0.0`),
/// temporarily lifting tiny `< 1600 mm^2` crumbs that split large cavities and restoring them cleanly afterward.
fn evacuate_right_tail_zero_loss(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    deadline: Instant,
) {
    let sheet_l = prep.problem.length;
    let global_max_x = used_length(&state.instances);
    if global_max_x < 450.0 {
        return;
    }

    let backup_tfs: Vec<RigidTransform> = state.instances.iter().map(|x| x.tf).collect();
    let mut is_lifted = vec![false; state.instances.len()];
    let mut lifted: Vec<(usize, RigidTransform)> = Vec::with_capacity(36);

    // 1. Temporarily lift up to 32 tiny interior crumbs (`area < 1600 mm^2`) so they don't bisect 50,000 mm^2 holes
    for (idx, inst) in state.instances.iter().enumerate() {
        let area = prep.pieces[inst.spec_idx].area;
        if area < 1600.0
            && inst.aabb.min_x > global_max_x * 0.22
            && inst.aabb.max_x < global_max_x - 220.0
        {
            is_lifted[idx] = true;
            lifted.push((idx, inst.tf));
            if lifted.len() >= 32 {
                break;
            }
        }
    }
    for &(idx, _) in &lifted {
        state.grid.remove(idx);
    }

    // 2. Sort remaining pieces by `aabb.max_x` descending (peel the rightmost shell inward!)
    let mut tail_order: Vec<usize> = (0..state.instances.len())
        .filter(|&i| !is_lifted[i] && state.instances[i].aabb.max_x > global_max_x - 950.0)
        .collect();
    tail_order.sort_by(|&a, &b| {
        state.instances[b]
            .aabb
            .max_x
            .partial_cmp(&state.instances[a].aabb.max_x)
            .unwrap()
    });
    tail_order.truncate(110);

    let mut cav_pts = Vec::with_capacity(56);
    let mut vacated_pivots: Vec<Vec2> = Vec::with_capacity(32);
    let mut moved_any = false;
    let mut moved_cnt = 0usize;
    state
        .grid
        .collect_cavity_targets((global_max_x - 160.0).max(120.0), 52, &mut cav_pts);

    for &idx in &tail_order {
        if Instant::now() >= deadline {
            break;
        }
        if cav_pts.is_empty() {
            break;
        }
        let cur_max_x = state.instances[idx].aabb.max_x;
        let strict_cap_x = cur_max_x - 35.0;
        if strict_cap_x <= 120.0 {
            continue;
        }
        let spec_idx = state.instances[idx].spec_idx;
        let pp = &prep.pieces[spec_idx];
        let old_piv = current_world_pivot(prep, &state.instances[idx]);
        let max_angs = pp.candidate_angles.len().min(12);

        let mut placed_tf: Option<RigidTransform> = None;
        'pt_loop: for &pt in &cav_pts {
            if Instant::now() >= deadline {
                break 'pt_loop;
            }
            if pt.x >= strict_cap_x {
                continue;
            }
            for ai in 0..max_angs {
                let theta = pp.candidate_angles[ai];
                let Some(bounds) = valid_pivot_bounds(prep, spec_idx, theta, strict_cap_x) else {
                    continue;
                };
                let (lx, hx, ly, hy) = bounds;
                if pt.x > hx + 30.0 {
                    continue;
                }
                for &(dx, dy) in &[
                    (0.0_f64, 0.0_f64),
                    (0.0, -14.0),
                    (0.0, 14.0),
                    (0.0, -26.0),
                    (0.0, 26.0),
                    (-18.0, 0.0),
                    (18.0, 0.0),
                    (-16.0, -16.0),
                    (-16.0, 16.0),
                ] {
                    let cand_p = Vec2::new((pt.x + dx).clamp(lx, hx), (pt.y + dy).clamp(ly, hy));
                    let tf0 = RigidTransform::around_pivot(theta, pp.pivot, cand_p);
                    if state.eval_piece_at_bounded(prep, idx, tf0, 1e-12).is_some() {
                        let settled =
                            settle_zero_loss_in_cavity(prep, state, idx, theta, cand_p, bounds);
                        if state
                            .eval_piece_at_bounded(prep, idx, settled, 1e-12)
                            .is_some()
                        {
                            placed_tf = Some(settled);
                        } else {
                            placed_tf = Some(tf0);
                        }
                        break 'pt_loop;
                    }
                }
            }
        }

        if let Some(win_tf) = placed_tf {
            vacated_pivots.push(old_piv);
            state.move_piece(prep, idx, win_tf);
            moved_any = true;
            moved_cnt += 1;
            if (moved_cnt & 3) == 0 {
                let cur_mx = used_length(&state.instances);
                state.grid.collect_cavity_targets(
                    (cur_mx - 120.0).max(120.0),
                    52,
                    &mut cav_pts,
                );
            }
        }
    }

    // 3. Restore all lifted crumbs (largest first) into left cavities or their original / vacated spots
    if !lifted.is_empty() {
        if !moved_any {
            for &(idx, _) in &lifted {
                let inst = &state.instances[idx];
                state.grid.upsert_precise(
                    idx,
                    inst.aabb,
                    &inst.edge_chunks[..(inst.num_chunks as usize)],
                    &inst.world_poly,
                );
            }
            return;
        }

        lifted.sort_by(|&(a, _), &(b, _)| {
            prep.pieces[state.instances[b].spec_idx]
                .area
                .partial_cmp(&prep.pieces[state.instances[a].spec_idx].area)
                .unwrap()
        });
        let new_max_x = state
            .instances
            .iter()
            .enumerate()
            .filter(|&(i, _)| !is_lifted[i])
            .map(|(_, x)| x.aabb.max_x)
            .fold(200.0_f64, f64::max)
            .min(sheet_l);
        state
            .grid
            .collect_cavity_targets(new_max_x, 48, &mut cav_pts);

        let mut all_crumbs_ok = true;
        for &(idx, orig_tf) in &lifted {
            let spec_idx = state.instances[idx].spec_idx;
            let pp = &prep.pieces[spec_idx];
            let mut restored: Option<RigidTransform> = None;

            // If original position wasn't covered by an evacuated piece and is already inside `new_max_x`, keep or beat it
            if state.instances[idx].aabb.max_x <= new_max_x
                && state
                    .eval_piece_at_bounded(prep, idx, orig_tf, 1e-12)
                    .is_some()
            {
                restored = Some(orig_tf);
            }
            if restored.is_none() {
                let max_a = pp.candidate_angles.len().min(8);
                'crumb_search: for &pt in cav_pts.iter().chain(vacated_pivots.iter()) {
                    for ai in 0..max_a {
                        let theta = pp.candidate_angles[ai];
                        let Some(bounds) =
                            valid_pivot_bounds(prep, spec_idx, theta, new_max_x.max(400.0))
                        else {
                            continue;
                        };
                        let (lx, hx, ly, hy) = bounds;
                        for &(dx, dy) in &[
                            (0.0_f64, 0.0_f64),
                            (-12.0, 0.0),
                            (12.0, 0.0),
                            (0.0, -12.0),
                            (0.0, 12.0),
                        ] {
                            let cp = Vec2::new((pt.x + dx).clamp(lx, hx), (pt.y + dy).clamp(ly, hy));
                            let tf = RigidTransform::around_pivot(theta, pp.pivot, cp);
                            if state.eval_piece_at_bounded(prep, idx, tf, 1e-12).is_some() {
                                restored = Some(settle_zero_loss_in_cavity(
                                    prep, state, idx, theta, cp, bounds,
                                ));
                                break 'crumb_search;
                            }
                        }
                    }
                }
            }
            if restored.is_none()
                && state
                    .eval_piece_at_bounded(prep, idx, orig_tf, 1e-12)
                    .is_some()
            {
                restored = Some(orig_tf);
            }

            if let Some(rtf) = restored {
                let spec = state.instances[idx].spec_idx;
                let sid = state.instances[idx].set_id;
                crate::solver::update_instance_in_place(&mut state.instances[idx], prep, spec, sid, rtf);
                let inst = &state.instances[idx];
                state.grid.upsert_precise(
                    idx,
                    inst.aabb,
                    &inst.edge_chunks[..(inst.num_chunks as usize)],
                    &inst.world_poly,
                );
            } else {
                all_crumbs_ok = false;
                break;
            }
        }

        if !all_crumbs_ok {
            // Hard invariant fallback: restore exact pre-evacuation snapshot (`0.0` loss guaranteed)
            for (i, &tf) in backup_tfs.iter().enumerate() {
                let spec = state.instances[i].spec_idx;
                let sid = state.instances[i].set_id;
                crate::solver::update_instance_in_place(&mut state.instances[i], prep, spec, sid, tf);
                let inst = &state.instances[i];
                state.grid.upsert_precise(
                    i,
                    inst.aabb,
                    &inst.edge_chunks[..(inst.num_chunks as usize)],
                    &inst.world_poly,
                );
            }
        }
        state.recompute_all_losses(prep);
    }
}

/// Short local Sparrow repair (200-500 ms) for near-valid Stage 1 / lattice layouts that have
/// tiny (< 1 mm) gap grazes or slight right-edge overhang instead of rejecting them outright.
pub fn repair_near_valid_layout(
    prep: &PreparedProblem,
    cand: &[PlacedInstance],
    n_target: usize,
    budget: Duration,
    hard_deadline: Instant,
) -> Option<(Vec<PlacedInstance>, Solution)> {
    if cand.is_empty() || n_target == 0 || Instant::now() >= hard_deadline {
        return None;
    }
    let sheet_l = prep.problem.length;
    let repair_deadline = (Instant::now() + budget).min(hard_deadline);
    let mut insts = cand.to_vec();

    // Clamp any piece protruding slightly past `sheet_l` into `[0, sheet_l]` before local separation
    for inst in &mut insts {
        if inst.aabb.max_x > sheet_l - STAGE2_SHEET_MARGIN
            || inst.aabb.min_x < STAGE2_SHEET_MARGIN
            || inst.aabb.min_y < STAGE2_SHEET_MARGIN
            || inst.aabb.max_y > prep.problem.width - STAGE2_SHEET_MARGIN
        {
            let spec_idx = inst.spec_idx;
            let theta = inst.tf.theta;
            let piv = current_world_pivot(prep, inst);
            if let Some((lx, hx, ly, hy)) = valid_pivot_bounds(prep, spec_idx, theta, sheet_l) {
                let tf = RigidTransform::around_pivot(
                    theta,
                    prep.pieces[spec_idx].pivot,
                    Vec2::new(piv.x.clamp(lx, hx), piv.y.clamp(ly, hy)),
                );
                *inst = build_instance(prep, spec_idx, inst.set_id, tf);
            }
        }
    }

    let mut state = LayoutState::new(prep, insts, sheet_l);
    if state.total_raw_loss <= 1e-12 {
        let sol = instances_to_solution(prep, &state.instances);
        let rep = verify_solution(&prep.problem, &sol);
        if rep.valid && rep.n == n_target {
            return Some((state.instances, sol));
        }
    }
    if state.total_raw_loss > 48.0 {
        return None;
    }

    let mut rng = StdRng::seed_from_u64(0x5EED_CAFE ^ (n_target as u64).wrapping_mul(0x9E37_79B9));
    let mut step = 0usize;
    while Instant::now() < repair_deadline {
        step += 1;
        if state.total_raw_loss <= 1e-12 {
            state.recompute_all_losses(prep);
            if state.total_raw_loss <= 1e-12 {
                let sol = instances_to_solution(prep, &state.instances);
                let rep = verify_solution(&prep.problem, &sol);
                if rep.valid && rep.n == n_target {
                    return Some((state.instances, sol));
                }
            }
        }
        let Some(p_idx) = pick_colliding_piece(&state, &mut rng) else {
            state.recompute_all_losses(prep);
            if state.total_raw_loss <= 1e-12 {
                let sol = instances_to_solution(prep, &state.instances);
                let rep = verify_solution(&prep.problem, &sol);
                if rep.valid && rep.n == n_target {
                    return Some((state.instances, sol));
                }
            }
            break;
        };
        coordinate_descent_piece(prep, &mut state, p_idx, &mut rng);
        if state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 28.0 {
            simplex_refine_piece(prep, &mut state, p_idx);
        }
        if step.is_multiple_of(6) && state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 36.0
        {
            try_neighbor_push(prep, &mut state, p_idx, &mut rng);
        }
        if step.is_multiple_of(24) {
            state.update_gls_weights(prep);
        }
    }

    state.recompute_all_losses(prep);
    if state.total_raw_loss <= 1e-12 {
        let sol = instances_to_solution(prep, &state.instances);
        let rep = verify_solution(&prep.problem, &sol);
        if rep.valid && rep.n == n_target {
            return Some((state.instances, sol));
        }
    }
    None
}

pub fn run_stage2_portfolio(
    prep: &PreparedProblem,
    lattice_cells: &crate::solver::lattice::LatticeCellSets,
    mut best_instances: Vec<PlacedInstance>,
    mut best_sol: Solution,
    mut best_n: usize,
    base_seed: u64,
    early_stop: bool,
    deadline: Instant,
) -> (Solution, usize) {
    let num_workers = rayon::current_num_threads().clamp(1, 32);
    // V11 level restarts: `epoch` counts restarts of the same `n_target`; seeds of epoch 0 are cached.
    let mut epoch: u64 = 0;
    let mut cached_seeds: Vec<(f64, Vec<PlacedInstance>)> = Vec::new();
    // V11.1 ladder order of lattice variants (tightest first); starts from the variants that most often pack
    // tightest at high `n` and is re-ranked by measured `used_max_x` after every level.
    let mut lead_rank: Vec<usize> = vec![0, 4, 17, 1, 6, 15, 23, 24, 3, 7, 16, 18];
    let trace = std::env::var_os("FABRIC_NEST_TRACE").is_some();
    let has_lattice = lattice_cells.iter().any(|c| !c.is_empty());

    while best_n < prep.n_max_strict && Instant::now() + Duration::from_millis(80) < deadline {
        // Compact previous valid layout leftward before fanning out workers (throttled when > 650 pieces & tail is wide open)
        if !best_instances.is_empty()
            && (best_instances.len() <= 650
                || best_n.is_multiple_of(6)
                || used_length(&best_instances) > prep.problem.length * 0.88)
        {
            let compact_cap = (Instant::now() + Duration::from_millis(650)).min(deadline);
            best_instances = compact_valid_layout_left(prep, &best_instances, compact_cap);
        }

        // Fast exact mixed-set Tail-Box & Cavity probe right after Left-Gravity compaction freed tail slack!
        if best_n >= 1 && Instant::now() + Duration::from_millis(220) < deadline {
            let tail_dl = (Instant::now() + Duration::from_millis(320)).min(deadline);
            if let Some(appended) = crate::solver::constructive::try_append_sets_into_tail_and_cavities(
                prep,
                lattice_cells,
                &best_instances,
                tail_dl,
            ) {
                let n_app = appended.len() / prep.pieces_per_set.max(1);
                if n_app > best_n {
                    let sol = instances_to_solution(prep, &appended);
                    let rep = verify_solution(&prep.problem, &sol);
                    if rep.valid && rep.n > best_n {
                        if trace {
                            eprintln!(
                                "[trace] stage2 tail-box instant append n={} -> {} (used_max_x={:.1})",
                                best_n,
                                rep.n,
                                used_length(&appended)
                            );
                        }
                        best_n = rep.n;
                        crate::solver::publish_best(rep.n, &sol);
                        best_sol = sol;
                        best_instances = appended;
                        continue;
                    }
                }
            }
        }

        let n_target = best_n + 1;
        let total_pieces = n_target * prep.pieces_per_set;
        let prev_util =
            ((best_n as f64) * prep.problem.set_area()) / prep.problem.sheet_area().max(1.0);
        let mut shared = LevelShared::new(
            Instant::now(),
            deadline,
            prep.pieces_per_set,
            n_target,
            prev_util,
        );

        // Precompute extended-strip V9 lattice seeds (16 regimes) + Bidirectional Jostle & MacroBrick seeds in parallel
        let mut instant_win: Option<(Vec<PlacedInstance>, Solution)> = None;
        let use_jostle_seeds = n_target <= 20
            && n_target * prep.pieces_per_set <= 760
            && (prep.pieces.len() >= 8 || n_target <= 11);
        if epoch > 0 {
            // Restarted level: reuse epoch-0 seeds, rotated so a different seed leads this time
            let mut rot = cached_seeds.clone();
            if !rot.is_empty() {
                let k = (epoch as usize) % rot.len();
                rot.rotate_left(k);
            }
            shared.lattice_seeds = rot;
        } else if (has_lattice || use_jostle_seeds)
            && best_n >= 2
            && Instant::now() + Duration::from_millis(450) < deadline
        {
            let sheet_l = prep.problem.length;
            let ext_cap = sheet_l * 1.20;
            let n_thr = rayon::current_num_threads().max(1);
            let first_ext = crate::solver::lattice::FIRST_EXT_VARIANT;
            let num_vars = crate::solver::lattice::NUM_LATTICE_VARIANTS;
            // `fit_found` lets the remaining variants of a batch stop as soon as one of them fits `L`.
            let fit_found = std::sync::atomic::AtomicBool::new(false);
            let lat_seed_pack = |vars: Vec<usize>, dl: Instant| -> Vec<(usize, f64, Vec<PlacedInstance>)> {
                let pack = |v: usize| {
                    let insts = crate::solver::lattice::pack_lattice_for_n(
                        prep,
                        lattice_cells,
                        n_target,
                        ext_cap,
                        v,
                        Some(&fit_found),
                        dl,
                    )?;
                    let mx = used_length(&insts);
                    if mx <= sheet_l {
                        fit_found.store(true, std::sync::atomic::Ordering::Relaxed);
                    }
                    Some((v, mx, insts))
                };
                if total_pieces > crate::solver::lattice::LATTICE_SEQ_PIECES {
                    // Huge level: one layout in memory at a time (see `LATTICE_SEQ_PIECES`).
                    let mut out = Vec::new();
                    for v in vars {
                        if fit_found.load(std::sync::atomic::Ordering::Relaxed) {
                            break;
                        }
                        out.extend(pack(v));
                    }
                    out
                } else {
                    vars.into_par_iter().filter_map(pack).collect()
                }
            };
            let mut cands: Vec<(f64, Vec<PlacedInstance>)> = Vec::new();
            let mut ranked: Vec<(f64, usize)> = Vec::new();
            // V11.1 variant ladder: the lattice variants that packed tightest at the previous level run FIRST on a
            // budget long enough to finish (one large-`n` variant needs ~5-15 s while the V9 seed budget is <= 5.4 s
            // for all 22). A variant that fits `L` wins the level outright; otherwise it is ranked and kept as a seed.
            let mut lead: Vec<usize> = Vec::new();
            if has_lattice {
                let k = n_thr.clamp(2, 6);
                lead = lead_rank
                    .iter()
                    .copied()
                    .filter(|&v| v < num_vars && (v < first_ext || lattice_cells.has_extended()))
                    .take(k)
                    .collect();
                let rem0 = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
                let lead_dl = (Instant::now() + Duration::from_secs_f64((rem0 * 0.22).clamp(0.2, 20.0)))
                    .min(deadline);
                let t_lead = Instant::now();
                for (v, mx, insts) in lat_seed_pack(lead.clone(), lead_dl) {
                    ranked.push((mx, v));
                    cands.push((mx, insts));
                }
                if trace {
                    eprintln!(
                        "[trace] ladder n={} lead={:?} done={} best={:.1} in {:.2}s",
                        n_target,
                        lead,
                        ranked.len(),
                        ranked.iter().map(|r| r.0).fold(f64::INFINITY, f64::min),
                        t_lead.elapsed().as_secs_f64()
                    );
                }
            }
            let lead_won = cands.iter().any(|(mx, _)| *mx <= sheet_l);
            let rem_lvl = deadline.saturating_duration_since(Instant::now()).as_secs_f64();
            let t_scale = (8.0 / (n_thr as f64)).clamp(0.70, 2.20);
            let seed_budget = Duration::from_secs_f64((rem_lvl * 0.11 * t_scale).clamp(0.55, 5.40));
            let seed_deadline = (Instant::now() + seed_budget).min(deadline);
            let lat_seed_dl = if use_jostle_seeds {
                (Instant::now()
                    + Duration::from_secs_f64((seed_budget.as_secs_f64() * 0.54).max(0.28)))
                .min(seed_deadline)
            } else {
                seed_deadline
            };
            // V11 seed order: (1) V9 classic lattice variants on the V9 deadline, (2) V9 jostle seeds on the
            // full V9 seed deadline, then (3) V10 extended lattice variants and (4) excavated-frontier seed on an
            // EXTRA budget (small instances only), so V10 additions never starve the V9 seeds again.
            if has_lattice && !lead_won {
                let rest: Vec<usize> = (0..first_ext).filter(|v| !lead.contains(v)).collect();
                for (v, mx, insts) in lat_seed_pack(rest, lat_seed_dl) {
                    ranked.push((mx, v));
                    cands.push((mx, insts));
                }
            }
            let mut already_won_lat = cands.iter().any(|(mx, _)| *mx <= sheet_l);
            if use_jostle_seeds
                && !already_won_lat
                && Instant::now() + Duration::from_millis(120) < seed_deadline
            {
                // V9-exact jostle seeds (V9 strip-pack on V9 cells and the V9 seed deadline): V10's rewritten
                // brick decomposition lost seeds V9 relied on (e.g. `set_000768` n=15 via a 6020 mm repair seed).
                let js_seeds = crate::solver::strip_pack_v9::solve_extended_jostle_seeds(
                    prep,
                    &lattice_cells.classic,
                    n_target,
                    sheet_l * 1.16,
                    seed_deadline,
                );
                already_won_lat |= js_seeds.iter().any(|(mx, _)| *mx <= sheet_l);
                cands.extend(js_seeds);
                // V10 jostle seeds on an EXTRA slice after the V9 seed deadline (superset, never instead of V9).
                if !already_won_lat {
                    let v10_dl = (Instant::now().max(seed_deadline)
                        + Duration::from_secs_f64((seed_budget.as_secs_f64() * 0.30).max(0.15)))
                    .min(deadline);
                    let js10 = crate::solver::strip_pack::solve_extended_jostle_seeds(
                        prep,
                        lattice_cells.for_aux(total_pieces),
                        n_target,
                        sheet_l * 1.16,
                        v10_dl,
                    );
                    already_won_lat |= js10.iter().any(|(mx, _)| *mx <= sheet_l);
                    cands.extend(js10);
                }
            }
            let extras_ok = total_pieces <= 650;
            if extras_ok && !already_won_lat {
                let extra = Duration::from_secs_f64((seed_budget.as_secs_f64() * 0.25).max(0.15));
                let extra_dl = (Instant::now().max(seed_deadline) + extra).min(deadline);
                if has_lattice && lattice_cells.has_extended() {
                    let ext_dl = (Instant::now()
                        + Duration::from_secs_f64(
                            extra_dl.saturating_duration_since(Instant::now()).as_secs_f64() * 0.55,
                        ))
                    .min(extra_dl);
                    let ext_rest: Vec<usize> = (first_ext..num_vars).filter(|v| !lead.contains(v)).collect();
                    for (v, mx, insts) in lat_seed_pack(ext_rest, ext_dl) {
                        already_won_lat |= mx <= sheet_l;
                        ranked.push((mx, v));
                        cands.push((mx, insts));
                    }
                }
                if !already_won_lat
                    && !best_instances.is_empty()
                    && Instant::now() + Duration::from_millis(140) < extra_dl
                {
                    if let Some(exc_seed) = crate::solver::strip_pack::build_excavated_frontier_seed(
                        prep,
                        lattice_cells.for_aux(total_pieces),
                        &best_instances,
                        sheet_l * 1.12,
                        STAGE2_SAFE_GAP,
                        extra_dl,
                    ) {
                        cands.push(exc_seed);
                    }
                }
            }
            if !ranked.is_empty() {
                ranked.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut next: Vec<usize> = ranked.iter().map(|r| r.1).collect();
                for &v in lead_rank.iter() {
                    if !next.contains(&v) {
                        next.push(v);
                    }
                }
                lead_rank = next;
            }
            cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let mut tried_repair = false;
            for (mx, insts) in &cands {
                if *mx <= sheet_l {
                    let sol = instances_to_solution(prep, insts);
                    let rep = verify_solution(&prep.problem, &sol);
                    if rep.valid && rep.n == n_target {
                        instant_win = Some((insts.clone(), sol));
                        break;
                    }
                    if !tried_repair {
                        tried_repair = true;
                        if let Some(repaired) = repair_near_valid_layout(
                            prep,
                            insts,
                            n_target,
                            Duration::from_millis(360),
                            deadline,
                        ) {
                            instant_win = Some(repaired);
                            break;
                        }
                    }
                } else if !tried_repair && *mx <= sheet_l + 58.0 {
                    // Slight right-edge overhang (<= 58 mm, e.g. `6021 mm` on `set_000119`!): try local Sparrow repair before full Stage 2
                    tried_repair = true;
                    if let Some(repaired) = repair_near_valid_layout(
                        prep,
                        insts,
                        n_target,
                        Duration::from_millis(950),
                        deadline,
                    ) {
                        instant_win = Some(repaired);
                        break;
                    }
                }
            }
            if instant_win.is_none() {
                let mut kept: Vec<(f64, Vec<PlacedInstance>)> = Vec::with_capacity(8);
                for (mx, insts) in cands {
                    if mx > sheet_l * 1.19 {
                        break;
                    }
                    if !kept.iter().any(|(kmx, _)| (kmx - mx).abs() < 0.25) {
                        kept.push((mx, insts));
                        if kept.len() >= 8 {
                            break;
                        }
                    }
                }
                cached_seeds = kept.clone();
                shared.lattice_seeds = kept;
            }
        }

        let prev_layout = &best_instances;
        let prev_len = used_length(prev_layout);
        let sheet_l = prep.problem.length;
        let won = if let Some(win) = instant_win {
            Some(win)
        } else {
            (0..num_workers).into_par_iter().for_each(|w_id| {
                let kind = assign_worker_kind(
                    w_id,
                    num_workers,
                    best_n,
                    prep.pieces.len(),
                    total_pieces,
                    has_lattice || !shared.lattice_seeds.is_empty(),
                    prev_len,
                    sheet_l,
                );
                let seed = base_seed
                    .wrapping_add((n_target as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_add((w_id as u64 + 1).wrapping_mul(0xBF58_476D_1CE4_E5B9))
                    ^ epoch.wrapping_mul(0xD1B5_4A32_D192_ED03);
                let mut rng = StdRng::seed_from_u64(seed);

                run_single_worker(
                    prep,
                    lattice_cells,
                    prev_layout,
                    n_target,
                    kind,
                    w_id,
                    &mut rng,
                    &shared,
                );
            });
            shared.winner.lock().unwrap().take()
        };
        if trace {
            let secs = shared.level_start.elapsed().as_secs_f64().max(1e-3);
            let evals = shared.evals.load(Ordering::Relaxed) as f64;
            let compressed = shared
                .shortest_prev
                .lock()
                .unwrap()
                .as_ref()
                .map_or(-1.0, |l| used_length(l));
            eprintln!(
                "[trace] level n={} epoch={} solved={} in {:.2}s | evals/s={:.0} | prev_len={:.1} compressed_len={:.1}",
                n_target,
                epoch,
                won.is_some(),
                secs,
                evals / secs,
                prev_len,
                compressed
            );
        }
        if let Some((new_insts, new_sol)) = won {
            crate::solver::publish_best(n_target, &new_sol);
            best_instances = new_insts;
            best_sol = new_sol;
            best_n = n_target;
            epoch = 0;
            cached_seeds.clear();
        } else if !early_stop && Instant::now() + Duration::from_secs(4) < deadline {
            epoch += 1;
        } else {
            break;
        }
    }

    (best_sol, best_n)
}

fn assign_worker_kind(
    w_id: usize,
    num_workers: usize,
    base_n: usize,
    num_specs: usize,
    total_pieces: usize,
    has_lattice: bool,
    prev_len: f64,
    sheet_l: f64,
) -> WorkerKind {
    if base_n == 0 {
        return WorkerKind::FromScratch;
    }
    if num_workers == 1 {
        return WorkerKind::TailFrontier;
    }
    let n_compress = if num_workers >= 16 && prev_len > sheet_l * 0.975 {
        2
    } else if num_workers >= 6 {
        1
    } else if num_workers >= 4 && prev_len > sheet_l * 0.88 {
        1
    } else {
        0
    };
    if base_n >= 4 && w_id + n_compress >= num_workers {
        return WorkerKind::Compress;
    }
    let low_n_fragmented = base_n <= 9 && num_specs >= 10 && base_n >= 3;
    let can_jostle_lns = base_n >= 2 && base_n <= 24 && total_pieces <= 760;
    let use_lat = has_lattice && base_n >= 2;
    if num_workers <= 5 {
        return match w_id {
            0 if use_lat => WorkerKind::LatticeSeed,
            0 => WorkerKind::StripShrink,
            1 => WorkerKind::StripShrink,
            2 if can_jostle_lns && total_pieces <= 480 => WorkerKind::JostleLns,
            2 if low_n_fragmented => WorkerKind::PeriodicBlock,
            2 if use_lat => WorkerKind::LatticeSeed,
            _ => WorkerKind::TailFrontier,
        };
    }
    let slot = (w_id * 100) / num_workers;
    if base_n == 1 {
        return if slot < 45 {
            WorkerKind::SmartInSheet
        } else if slot < 80 {
            WorkerKind::StripShrink
        } else {
            WorkerKind::FromScratch
        };
    }
    if low_n_fragmented {
        return if slot < 18 {
            WorkerKind::TailFrontier
        } else if slot < 42 {
            WorkerKind::JostleLns
        } else if slot < 66 {
            WorkerKind::StripShrink
        } else if use_lat && slot < 86 {
            WorkerKind::LatticeSeed
        } else {
            WorkerKind::PeriodicBlock
        };
    }
    if total_pieces >= 180 && base_n >= 5 {
        if slot < 20 {
            WorkerKind::TailFrontier
        } else if can_jostle_lns && slot < 36 {
            WorkerKind::JostleLns
        } else if slot < 46 {
            WorkerKind::SmartInSheet
        } else if slot < 72 {
            WorkerKind::StripShrink
        } else if use_lat && slot < 90 {
            WorkerKind::LatticeSeed
        } else {
            WorkerKind::PeriodicBlock
        }
    } else if slot < 22 {
        WorkerKind::TailFrontier
    } else if can_jostle_lns && slot < 40 {
        WorkerKind::JostleLns
    } else if slot < 50 {
        WorkerKind::SmartInSheet
    } else if slot < 76 {
        WorkerKind::StripShrink
    } else if use_lat && slot < 92 {
        WorkerKind::LatticeSeed
    } else {
        WorkerKind::PeriodicBlock
    }
}

#[allow(clippy::too_many_arguments)]
fn run_single_worker(
    prep: &PreparedProblem,
    lattice_cells: &crate::solver::lattice::LatticeCellSets,
    prev_layout: &[PlacedInstance],
    n_target: usize,
    kind: WorkerKind,
    worker_id: usize,
    rng: &mut StdRng,
    shared: &LevelShared,
) {
    if shared.should_stop() {
        return;
    }
    let sheet_l = prep.problem.length;

    if kind == WorkerKind::Compress {
        // Search like a normal worker briefly; start compressing early on tight layouts (`prev_len > 0.88 * L`).
        let wait_ms = if used_length(prev_layout) > sheet_l * 0.88 {
            300
        } else {
            800
        };
        let until = (shared.level_start + Duration::from_millis(wait_ms)).min(shared.hard_deadline);
        let mut state = build_initial_worker_state(
            prep,
            lattice_cells,
            &shared.lattice_seeds,
            prev_layout,
            n_target,
            kind,
            worker_id,
            0,
            rng,
            &shared.found_valid,
            shared.hard_deadline,
        );
        separate_loop(
            prep,
            lattice_cells,
            prev_layout,
            &mut state,
            n_target,
            worker_id,
            rng,
            shared,
            Some(until),
        );
        shared.flush_evals(&mut state);

        // On 4-5 vCPU cloud machines, time-slice Compress to ~32% of remaining budget (max 11s),
        // then pivot this thread into solving `n_target` on the newly compressed layout!
        let n_thr = rayon::current_num_threads().max(1);
        let compress_until = if n_thr <= 5 {
            let rem_ms = shared
                .hard_deadline
                .saturating_duration_since(Instant::now())
                .as_millis() as u64;
            let slice_ms = ((rem_ms * 26) / 100).clamp(900, 8_200);
            Some((Instant::now() + Duration::from_millis(slice_ms)).min(shared.hard_deadline))
        } else {
            None
        };
        run_compress_worker_until(
            prep,
            lattice_cells,
            prev_layout,
            n_target - 1,
            rng,
            shared,
            compress_until,
        );
        if compress_until.is_some() && !shared.should_stop() {
            let shortest = shared.shortest_prev.lock().unwrap().clone();
            let base: &[PlacedInstance] = shortest.as_deref().unwrap_or(prev_layout);
            let next_kind = if !shared.lattice_seeds.is_empty() {
                WorkerKind::LatticeSeed
            } else {
                WorkerKind::StripShrink
            };
            let mut post_state = build_initial_worker_state(
                prep,
                lattice_cells,
                &shared.lattice_seeds,
                base,
                n_target,
                next_kind,
                worker_id,
                1,
                rng,
                &shared.found_valid,
                shared.hard_deadline,
            );
            separate_loop(
                prep,
                lattice_cells,
                base,
                &mut post_state,
                n_target,
                worker_id,
                rng,
                shared,
                None,
            );
            shared.flush_evals(&mut post_state);
        }
        return;
    }

    if kind == WorkerKind::TailFrontier && !prev_layout.is_empty() {
        run_tail_frontier_worker(prep, prev_layout, n_target, worker_id, rng, shared);
        return;
    }

    if kind == WorkerKind::JostleLns {
        run_jostle_lns_worker(
            prep,
            lattice_cells,
            prev_layout,
            n_target,
            worker_id,
            rng,
            shared,
        );
        return;
    }

    if kind == WorkerKind::PeriodicBlock && n_target >= 4 {
        if let Some(seed_insts) =
            build_periodic_block_sparrow_seed(prep, n_target, worker_id, rng, shared)
        {
            let mut state = LayoutState::new(prep, seed_insts, sheet_l);
            separate_loop(
                prep,
                lattice_cells,
                prev_layout,
                &mut state,
                n_target,
                worker_id,
                rng,
                shared,
                None,
            );
            shared.flush_evals(&mut state);
            return;
        }
    }

    let mut state = build_initial_worker_state(
        prep,
        lattice_cells,
        &shared.lattice_seeds,
        prev_layout,
        n_target,
        kind,
        worker_id,
        0,
        rng,
        &shared.found_valid,
        shared.hard_deadline,
    );
    separate_loop(
        prep,
        lattice_cells,
        prev_layout,
        &mut state,
        n_target,
        worker_id,
        rng,
        shared,
        None,
    );
    shared.flush_evals(&mut state);
}

#[allow(clippy::too_many_arguments)]
fn build_initial_worker_state(
    prep: &PreparedProblem,
    lattice_cells: &crate::solver::lattice::LatticeCellSets,
    level_lattice_seeds: &[(f64, Vec<PlacedInstance>)],
    prev_layout: &[PlacedInstance],
    n_target: usize,
    kind: WorkerKind,
    worker_id: usize,
    restart_idx: usize,
    rng: &mut StdRng,
    abort_flag: &AtomicBool,
    deadline: Instant,
) -> LayoutState {
    let sheet_l = prep.problem.length;
    match kind {
        WorkerKind::StripShrink => init_strip_shrink_smart(
            prep,
            prev_layout,
            n_target,
            worker_id + restart_idx,
            rng,
            abort_flag,
            deadline,
        ),
        WorkerKind::LatticeSeed => init_lattice_seed(
            prep,
            lattice_cells,
            level_lattice_seeds,
            prev_layout,
            n_target,
            worker_id + restart_idx * 5,
            rng,
            abort_flag,
            deadline,
        ),
        WorkerKind::SmartInSheet
        | WorkerKind::JostleLns
        | WorkerKind::TailFrontier
        | WorkerKind::PeriodicBlock
        | WorkerKind::Compress => init_smart_in_sheet(prep, prev_layout, n_target, rng, deadline),
        WorkerKind::FromScratch => {
            let insts = init_from_scratch(prep, n_target, rng);
            LayoutState::new(prep, insts, sheet_l)
        }
    }
}

pub fn separate_single_thread_for_test(
    prep: &PreparedProblem,
    n_target: usize,
    seed: u64,
    budget: Duration,
) -> Option<Solution> {
    let now = Instant::now();
    let shared = LevelShared::new(now, now + budget, prep.pieces_per_set, n_target, 0.0);
    let mut rng = StdRng::seed_from_u64(seed);
    let insts = init_from_scratch(prep, n_target, &mut rng);
    let mut state = LayoutState::new(prep, insts, prep.problem.length);
    separate_loop(prep, &crate::solver::lattice::LatticeCellSets::default(), &[], &mut state, n_target, 0, &mut rng, &shared, None);
    let res = shared.winner.lock().unwrap().take().map(|(_, s)| s);
    res
}

#[allow(clippy::too_many_arguments)]
fn separate_loop(
    prep: &PreparedProblem,
    lattice_cells: &crate::solver::lattice::LatticeCellSets,
    prev_layout: &[PlacedInstance],
    state: &mut LayoutState,
    n_target: usize,
    worker_id: usize,
    rng: &mut StdRng,
    shared: &LevelShared,
    until: Option<Instant>,
) {
    let sheet_l = prep.problem.length;
    let n_pieces = state.instances.len();
    if n_pieces == 0 {
        return;
    }

    let gls_period = n_pieces.clamp(28, 150);
    let ruin_period = gls_period * 5;
    let restart_limit = 4usize;
    let mut ruins_without_global_improve = 0usize;
    let mut restart_count = 0usize;

    let mut steps_since_best = 0usize;
    let mut best_local_raw = f64::INFINITY;
    let mut best_snapshot: Vec<RigidTransform> = state.instances.iter().map(|x| x.tf).collect();
    let mut sparse_pts = Vec::with_capacity(16);
    let mut cur_base_len = if prev_layout.is_empty() {
        f64::INFINITY
    } else {
        used_length(prev_layout)
    };
    let mut iter = 0usize;

    while !shared.should_stop() {
        iter += 1;
        if (iter & 63) == 0 && until.is_some_and(|t| Instant::now() >= t) {
            return;
        }

        if state.total_raw_loss <= 1e-12 {
            state.recompute_all_losses(prep);
            if state.total_raw_loss <= 1e-12 {
                if state.active_length <= sheet_l + 1e-9 {
                    if state.active_length > sheet_l {
                        state.set_active_length(prep, sheet_l);
                    }
                    if state.total_raw_loss <= 1e-12
                        && shared.try_publish_valid(prep, &state.instances, n_target)
                    {
                        return;
                    }
                } else {
                    let max_x = state
                        .instances
                        .iter()
                        .map(|inst| inst.aabb.max_x)
                        .fold(sheet_l, f64::max);
                    shared.report_shrink_progress(max_x, sheet_l);
                    let excess = max_x - sheet_l;
                    let shrunk = if excess <= 14.0 {
                        sheet_l
                    } else {
                        let step = (max_x * 0.0048).clamp(8.0, 26.0).min(excess * 0.60);
                        (max_x - step).max(sheet_l)
                    };
                    // True Sparrow strip shrink: ONLY pull the rightmost frontier pieces protruding
                    // past `shrunk` instead of scaling all interior pieces into hundreds of overlaps!
                    for idx in 0..n_pieces {
                        if state.instances[idx].aabb.max_x > shrunk - STAGE2_SHEET_MARGIN {
                            let spec_idx = state.instances[idx].spec_idx;
                            let theta = state.instances[idx].tf.theta;
                            let pivot_world = current_world_pivot(prep, &state.instances[idx]);
                            if let Some((lx, hx, ly, hy)) =
                                valid_pivot_bounds(prep, spec_idx, theta, shrunk)
                            {
                                let nx = pivot_world.x.clamp(lx, hx);
                                let ny = pivot_world.y.clamp(ly, hy);
                                let pp = &prep.pieces[spec_idx];
                                let ntf = RigidTransform::around_pivot(
                                    theta,
                                    pp.pivot,
                                    Vec2::new(nx, ny),
                                );
                                state.move_piece(prep, idx, ntf);
                            }
                        }
                    }
                    state.gls.decay(0.72);
                    state.set_active_length(prep, shrunk);
                    best_local_raw = state.total_raw_loss;
                    steps_since_best = 0;
                    ruins_without_global_improve = 0;
                    continue;
                }
            }
        }

        if state.active_length <= sheet_l + 1e-9 {
            shared.report_loss(state.total_raw_loss);
        } else if state.active_length <= sheet_l * 1.015
            && state.total_raw_loss < shared.stagnation_loss_floor
        {
            shared.report_near_shrink();
        }

        if state.total_raw_loss + 1e-5 < best_local_raw {
            if state.total_raw_loss < best_local_raw * 0.96 - 0.1 {
                ruins_without_global_improve = 0;
            }
            best_local_raw = state.total_raw_loss;
            for (dst, inst) in best_snapshot.iter_mut().zip(state.instances.iter()) {
                *dst = inst.tf;
            }
            steps_since_best = 0;
        } else {
            steps_since_best += 1;
        }

        let Some(p_idx) = pick_colliding_piece(state, rng) else {
            state.recompute_all_losses(prep);
            if state.total_raw_loss <= 1e-12 && state.active_length <= sheet_l + 1e-9 {
                let _ = shared.try_publish_valid(prep, &state.instances, n_target);
                return;
            }
            continue;
        };

        // 1. Exact AABB-clamped Global Jump across uniformly sampled sparse cells
        let jump_k = if n_pieces > 800 { 8 } else { 12 };
        state.grid.sample_sparsest_points(
            state.active_length,
            iter.wrapping_mul(31).wrapping_add(p_idx * 7 + worker_id),
            jump_k,
            &mut sparse_pts,
        );
        try_global_jump(prep, state, p_idx, &sparse_pts, rng);

        // 2. Two-Phase Coarse-to-Fine Continuous Coordinate Descent + 3D Nelder-Mead Simplex
        if state.piece_raw[p_idx] > 0.0 {
            coordinate_descent_piece(prep, state, p_idx, rng);
            if state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 28.0 {
                simplex_refine_piece(prep, state, p_idx);
            }
        }

        // 2b. Coupled-pair rigid shift/rotation for docked 180-deg & chiral (A+B) partners, plus neighbor push
        if state.piece_raw[p_idx] > 0.0
            && state.piece_raw[p_idx] <= 44.0
            && steps_since_best.is_multiple_of(8)
        {
            try_coupled_pair_move(prep, state, p_idx, rng);
        }
        if steps_since_best > 0
            && steps_since_best.is_multiple_of((gls_period / 2).max(12))
            && state.piece_raw[p_idx] > 0.0
            && state.piece_raw[p_idx] <= 36.0
        {
            try_neighbor_push(prep, state, p_idx, rng);
        }

        // 3. Periodic GLS boost + Swap escape + Crystal Row/Tail-90 Morph + Non-local Teleport
        if steps_since_best > 0 && steps_since_best.is_multiple_of(gls_period) {
            state.update_gls_weights(prep);
            try_swap_escape(prep, state, p_idx, rng);
            if state.total_raw_loss > 0.0 {
                try_crystal_row_and_tail_morph(prep, state, p_idx, rng);
            }

            if steps_since_best.is_multiple_of(gls_period * 2) && state.piece_raw[p_idx] > 0.0 {
                try_nonlocal_teleport(prep, state, p_idx, &sparse_pts, rng);
            }

            if state.active_length > sheet_l && steps_since_best >= ruin_period * 2 {
                let next_l = (sheet_l + (state.active_length - sheet_l) * 0.85).max(sheet_l);
                state.set_active_length(prep, next_l);
            }
        }

        // 4. Ruin-and-Recreate hotspot OR fresh multi-config worker restart when deeply stuck
        //    (or immediate hot-restart when a Compress worker significantly shortened `prev_layout`!)
        let latest_short_len = shared.shortest_prev_len();
        let compress_breakthrough = !prev_layout.is_empty()
            && latest_short_len + 35.0 < cur_base_len
            && steps_since_best >= gls_period * 2
            && best_local_raw > 14.0;

        let near_sheet_shrink =
            state.active_length > sheet_l && state.active_length <= sheet_l * 1.035;
        let eff_restart_limit = if near_sheet_shrink {
            restart_limit * 2 + 2
        } else {
            restart_limit
        };

        if compress_breakthrough || steps_since_best >= ruin_period {
            ruins_without_global_improve += 1;
            if (!near_sheet_shrink && compress_breakthrough)
                || (!prev_layout.is_empty()
                    && ruins_without_global_improve >= eff_restart_limit
                    && best_local_raw > 22.0)
            {
                restart_count += 1;
                shared.flush_evals(state);
                let next_kind = match (worker_id + restart_count) % 4 {
                    0 => WorkerKind::TailFrontier,
                    1 => WorkerKind::StripShrink,
                    2 if !shared.lattice_seeds.is_empty()
                        || lattice_cells.iter().any(|c| !c.is_empty()) =>
                    {
                        WorkerKind::LatticeSeed
                    }
                    _ => WorkerKind::SmartInSheet,
                };
                // Restart from the shortest compressed `n` layout when a Compress worker found one.
                let shortest = shared.shortest_prev.lock().unwrap().clone();
                if let Some(ref sh) = shortest {
                    cur_base_len = used_length(sh);
                }
                let base: &[PlacedInstance] = shortest.as_deref().unwrap_or(prev_layout);
                *state = build_initial_worker_state(
                    prep,
                    lattice_cells,
                    &shared.lattice_seeds,
                    base,
                    n_target,
                    next_kind,
                    worker_id,
                    restart_count,
                    rng,
                    &shared.found_valid,
                    shared.hard_deadline,
                );
                best_local_raw = state.total_raw_loss;
                for (dst, inst) in best_snapshot.iter_mut().zip(state.instances.iter()) {
                    *dst = inst.tf;
                }
                steps_since_best = 0;
                ruins_without_global_improve = 0;
                continue;
            }

            for (idx, &tf) in best_snapshot.iter().enumerate() {
                state.move_piece(prep, idx, tf);
            }
            ruin_and_recreate_hotspot(prep, lattice_cells, state, &mut sparse_pts, rng, shared);
            state.gls.decay(0.55);
            state.recompute_all_losses(prep);
            best_local_raw = state.total_raw_loss;
            steps_since_best = 0;
        }
    }
}

#[inline]
fn current_world_pivot(prep: &PreparedProblem, inst: &PlacedInstance) -> Vec2 {
    inst.tf.apply(prep.pieces[inst.spec_idx].pivot)
}

#[inline]
fn used_length(insts: &[PlacedInstance]) -> f64 {
    insts.iter().map(|i| i.aabb.max_x).fold(0.0, f64::max)
}

#[inline]
fn right_tail_mass(insts: &[PlacedInstance], ref_len: f64) -> f64 {
    let cut = (ref_len - 800.0).max(ref_len * 0.70);
    insts
        .iter()
        .map(|i| (i.aabb.max_x - cut).max(0.0))
        .sum::<f64>()
}

/// Picks an x-seam cut biased toward actual vertical band boundaries (lowest piece-crossing density)
/// so Mode B squeezes between lattice bands instead of slicing straight through a dense tiled band.
fn pick_low_density_seam(insts: &[PlacedInstance], best_len: f64, rng: &mut StdRng) -> f64 {
    const BINS: usize = 24;
    if insts.is_empty() || best_len < 200.0 {
        return best_len * rng.gen_range(0.15..0.85);
    }
    let mut cross = [0.0_f64; BINS];
    for inst in insts {
        let h = inst.aabb.height().max(1.0);
        for (bi, slot) in cross.iter_mut().enumerate() {
            let x = best_len * ((bi as f64 + 1.0) / ((BINS + 1) as f64));
            if inst.aabb.min_x < x && inst.aabb.max_x > x {
                *slot += h;
            }
        }
    }
    let mut ranked: [(usize, f64); BINS] = std::array::from_fn(|i| (i, cross[i]));
    ranked.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap());
    let pick_pool = 6.min(BINS);
    let chosen_bin = ranked[rng.gen_range(0..pick_pool)].0;
    let base_x = best_len * ((chosen_bin as f64 + 1.0) / ((BINS + 1) as f64));
    let jitter = (best_len / ((BINS + 1) as f64)) * rng.gen_range(-0.35..0.35);
    (base_x + jitter).clamp(best_len * 0.08, best_len * 0.92)
}

/// Hybrid Elastic-Cavity, Lattice-Recompress & Band-Seam/Frontier compression of a valid `base_n`-set layout:
/// - Initial pass: tries tighter lattice re-pack (`best_len - 10 mm`) + left-gravity compaction.
/// - Mode A: Localized Elastic Cavity Evacuation of rightmost frontier pieces into interior cavities.
/// - Mode B: Alternates Frontier-Only StripShrink and Low-Density Band-Seam Squeeze with a 650 ms per-round cap.
///
/// Publishes every verified shorter layout monotonically into `shared.publish_shortest_prev`.
#[cfg(test)]
fn run_compress_worker(
    prep: &PreparedProblem,
    lattice_cells: &crate::solver::lattice::LatticeCellSets,
    prev_layout: &[PlacedInstance],
    base_n: usize,
    rng: &mut StdRng,
    shared: &LevelShared,
) {
    run_compress_worker_until(prep, lattice_cells, prev_layout, base_n, rng, shared, None);
}

#[allow(clippy::too_many_arguments)]
fn run_compress_worker_until(
    prep: &PreparedProblem,
    lattice_cells: &crate::solver::lattice::LatticeCellSets,
    prev_layout: &[PlacedInstance],
    base_n: usize,
    rng: &mut StdRng,
    shared: &LevelShared,
    until: Option<Instant>,
) {
    if prev_layout.is_empty() {
        return;
    }
    let mut best = prev_layout.to_vec();
    let mut best_len = used_length(&best);
    let mut best_mass = right_tail_mass(&best, best_len);
    let n_pieces = best.len();
    let gls_period = n_pieces.clamp(28, 140);
    let stall_limit = gls_period * 4;
    let mut sparse = Vec::with_capacity(16);
    let mut round = 0usize;

    // Initial Lattice-Recompress bridge: if `lattice_cells` exist, probe tighter V7 lattice variants at `base_n`
    if !lattice_cells.is_empty()
        && lattice_cells.iter().any(|c| !c.is_empty())
        && base_n >= 2
        && !shared.should_stop()
    {
        let re_deadline = (Instant::now() + Duration::from_millis(420)).min(shared.hard_deadline);
        let try_cap = (best_len - 8.0).max(100.0);
        for v in 0..8usize {
            if shared.should_stop()
                || Instant::now() >= re_deadline
                || until.is_some_and(|t| Instant::now() >= t)
            {
                break;
            }
            let var = (v * 2 + rng.gen_range(0..3)) % crate::solver::lattice::NUM_LATTICE_VARIANTS;
            if let Some(cand) = crate::solver::lattice::pack_lattice_for_n(
                prep,
                lattice_cells,
                base_n,
                try_cap,
                var,
                Some(&shared.found_valid),
                re_deadline,
            ) {
                let cl = used_length(&cand);
                if cl + 0.5 < best_len {
                    let sol = instances_to_solution(prep, &cand);
                    let rep = verify_solution(&prep.problem, &sol);
                    if rep.valid && rep.n == base_n {
                        best = cand;
                        best_len = cl;
                        best_mass = right_tail_mass(&best, best_len);
                        shared.publish_shortest_prev(best.clone());
                    }
                }
            }
        }
    }

    while !shared.should_stop() && !until.is_some_and(|t| Instant::now() >= t) {
        round += 1;
        // Pull any shorter layout discovered by a sibling Compress worker
        if shared.shortest_prev_len() + 1.0 < best_len {
            if let Some(sh) = shared.shortest_prev.lock().unwrap().clone() {
                let sl = used_length(&sh);
                if sl < best_len {
                    best_len = sl;
                    best_mass = right_tail_mass(&sh, best_len);
                    best = sh;
                }
            }
        }

        // Mode A: Chain up to 8 consecutive Localized Elastic Cavity Evacuations so multi-row right columns
        // peel completely before compacting leftward and publishing!
        if n_pieces >= 6 && !round.is_multiple_of(3) {
            let mut chain_improved = false;
            for _chain in 0..8 {
                if shared.should_stop() {
                    break;
                }
                let Some(evac_layout) = try_elastic_cavity_evacuate_one(
                    prep,
                    &best,
                    best_len,
                    best_mass,
                    base_n,
                    rng,
                    shared,
                ) else {
                    break;
                };
                let sol = instances_to_solution(prep, &evac_layout);
                let rep = verify_solution(&prep.problem, &sol);
                if rep.valid && rep.n == base_n {
                    let nl = used_length(&evac_layout);
                    let nm = right_tail_mass(&evac_layout, best_len);
                    if nl + 0.05 < best_len || (nl <= best_len + 1e-3 && nm + 35.0 < best_mass) {
                        best = evac_layout;
                        if nl < best_len {
                            best_len = nl;
                        }
                        best_mass = right_tail_mass(&best, best_len);
                        chain_improved = true;
                    } else {
                        break;
                    }
                } else {
                    break;
                }
            }
            if chain_improved && !shared.should_stop() {
                let compact_cap =
                    (Instant::now() + Duration::from_millis(65)).min(shared.hard_deadline);
                let tightened = compact_valid_layout_left(prep, &best, compact_cap);
                let sol = instances_to_solution(prep, &tightened);
                let rep = verify_solution(&prep.problem, &sol);
                if rep.valid && rep.n == base_n {
                    let tl = used_length(&tightened);
                    let tm = right_tail_mass(&tightened, best_len);
                    if tl <= best_len + 1e-3 && (tl + 0.05 < best_len || tm <= best_mass + 1.0) {
                        best_len = tl.min(best_len);
                        best = tightened;
                        best_mass = right_tail_mass(&best, best_len);
                    }
                }
                if let Some(new_len) = shared.publish_shortest_prev(best.clone()) {
                    if (prep.problem.length - new_len) * prep.problem.width
                        >= prep.problem.set_area() * 0.52
                        && Instant::now() + Duration::from_millis(120) < shared.hard_deadline
                    {
                        let app_dl =
                            (Instant::now() + Duration::from_millis(160)).min(shared.hard_deadline);
                        if let Some(appended) =
                            crate::solver::constructive::try_append_sets_into_tail_and_cavities(
                                prep,
                                lattice_cells,
                                &best,
                                app_dl,
                            )
                        {
                            if appended.len() == (base_n + 1) * prep.pieces_per_set
                                && shared.try_publish_valid(prep, &appended, base_n + 1)
                            {
                                return;
                            }
                        }
                    }
                }
                continue;
            }
            if shared.should_stop() {
                break;
            }
        }

        // Mode B: Alternate Frontier-Only StripShrink (never crushes interior lattice bands!)
        // and Low-Density Band-Seam Squeeze, strictly capped at 650 ms per attempt!
        let frontier_only = (round % 2) == 1;
        let shrink_frac = if frontier_only {
            rng.gen_range(0.0018..0.0055)
        } else {
            rng.gen_range(0.0015..0.0048)
        };
        let target = (best_len * (1.0 - shrink_frac)).max(best_len - 32.0);
        let seam = pick_low_density_seam(&best, best_len, rng);
        let shift = (best_len - target).max(2.0);
        let squeezed: Vec<PlacedInstance> = best
            .iter()
            .map(|inst| {
                let piv = current_world_pivot(prep, inst);
                if frontier_only {
                    if inst.aabb.max_x <= target - STAGE2_SHEET_MARGIN {
                        return inst.clone();
                    }
                    let mut p = piv;
                    if let Some((lx, hx, ly, hy)) =
                        valid_pivot_bounds(prep, inst.spec_idx, inst.tf.theta, target)
                    {
                        p = Vec2::new(p.x.clamp(lx, hx), p.y.clamp(ly, hy));
                    }
                    let pp = &prep.pieces[inst.spec_idx];
                    let tf = RigidTransform::around_pivot(inst.tf.theta, pp.pivot, p);
                    return build_instance(prep, inst.spec_idx, inst.set_id, tf);
                }
                if piv.x <= seam {
                    return inst.clone();
                }
                let mut p = Vec2::new(piv.x - shift, piv.y);
                if let Some((lx, hx, ly, hy)) =
                    valid_pivot_bounds(prep, inst.spec_idx, inst.tf.theta, target)
                {
                    p = Vec2::new(p.x.clamp(lx, hx), p.y.clamp(ly, hy));
                }
                let pp = &prep.pieces[inst.spec_idx];
                let tf = RigidTransform::around_pivot(inst.tf.theta, pp.pivot, p);
                build_instance(prep, inst.spec_idx, inst.set_id, tf)
            })
            .collect();
        let mut state = LayoutState::new(prep, squeezed, target);

        let round_deadline = (Instant::now() + Duration::from_millis(650)).min(shared.hard_deadline);
        let mut best_raw = f64::INFINITY;
        let mut stall = 0usize;
        let mut iter = 0usize;
        while !shared.should_stop() && stall < stall_limit {
            iter += 1;
            if (iter & 15) == 0 && Instant::now() >= round_deadline {
                break;
            }
            if state.total_raw_loss <= 1e-12 {
                state.recompute_all_losses(prep);
                if state.total_raw_loss <= 1e-12 {
                    let sol = instances_to_solution(prep, &state.instances);
                    let rep = verify_solution(&prep.problem, &sol);
                    if rep.valid && rep.n == base_n {
                        let new_len = used_length(&state.instances);
                        if new_len + 0.05 < best_len {
                            best = state.instances.clone();
                            best_len = new_len;
                            best_mass = right_tail_mass(&best, best_len);
                            if let Some(pub_len) = shared.publish_shortest_prev(best.clone()) {
                                if (prep.problem.length - pub_len) * prep.problem.width
                                    >= prep.problem.set_area() * 0.52
                                    && Instant::now() + Duration::from_millis(120)
                                        < shared.hard_deadline
                                {
                                    let app_dl = (Instant::now() + Duration::from_millis(160))
                                        .min(shared.hard_deadline);
                                    if let Some(appended) =
                                        crate::solver::constructive::try_append_sets_into_tail_and_cavities(
                                            prep,
                                            lattice_cells,
                                            &best,
                                            app_dl,
                                        )
                                    {
                                        if appended.len() == (base_n + 1) * prep.pieces_per_set
                                            && shared.try_publish_valid(prep, &appended, base_n + 1)
                                        {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    break;
                }
            }
            if state.total_raw_loss + 1e-5 < best_raw {
                best_raw = state.total_raw_loss;
                stall = 0;
            } else {
                stall += 1;
            }
            let Some(p_idx) = pick_colliding_piece(&state, rng) else {
                state.recompute_all_losses(prep);
                continue;
            };
            state.grid.sample_sparsest_points(
                state.active_length,
                iter.wrapping_mul(31).wrapping_add(p_idx * 7),
                12,
                &mut sparse,
            );
            try_global_jump(prep, &mut state, p_idx, &sparse, rng);
            if state.piece_raw[p_idx] > 0.0 {
                coordinate_descent_piece(prep, &mut state, p_idx, rng);
                if state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 24.0 {
                    simplex_refine_piece(prep, &mut state, p_idx);
                }
                if iter.is_multiple_of(14)
                    && state.piece_raw[p_idx] > 0.0
                    && state.piece_raw[p_idx] <= 36.0
                {
                    try_neighbor_push(prep, &mut state, p_idx, rng);
                }
            }
            if stall > 0 && stall.is_multiple_of(gls_period) {
                state.update_gls_weights(prep);
            }
        }
        shared.flush_evals(&mut state);
    }
}

/// Attempts to pluck one rightmost frontier piece from `base` and wedge it into an interior cavity
/// (`x < best_len - 240 mm`), expanding the cavity elastically by moving ONLY the 12-24 local neighbors.
fn try_elastic_cavity_evacuate_one(
    prep: &PreparedProblem,
    base: &[PlacedInstance],
    best_len: f64,
    best_mass: f64,
    _base_n: usize,
    rng: &mut StdRng,
    shared: &LevelShared,
) -> Option<Vec<PlacedInstance>> {
    if best_len < 360.0 || shared.should_stop() {
        return None;
    }
    let mut frontier: Vec<usize> = (0..base.len())
        .filter(|&i| base[i].aabb.max_x >= best_len - 220.0)
        .collect();
    if frontier.is_empty() {
        return None;
    }
    frontier.sort_by(|&a, &b| base[b].aabb.max_x.partial_cmp(&base[a].aabb.max_x).unwrap());
    let pick_pool = frontier.len().min(10);
    let tail_idx = if rng.gen_bool(0.50) {
        frontier[0]
    } else {
        frontier[rng.gen_range(0..pick_pool)]
    };

    // Keep `active_cap >= best_len + 0.25` so untouched frozen sibling pieces at `x == best_len`
    // NEVER incur false `sheet_boundary_loss > 0`!
    let active_cap = (best_len + 0.25).min(prep.problem.length);
    let mut state = LayoutState::new(prep, base.to_vec(), active_cap);
    let cavity_limit_x = (state.instances[tail_idx].aabb.min_x - 45.0).min(best_len - 180.0);
    if cavity_limit_x <= 100.0 {
        shared.flush_evals(&mut state);
        return None;
    }

    let mut cav_pts = Vec::with_capacity(56);
    state
        .grid
        .collect_cavity_targets(cavity_limit_x, 44, &mut cav_pts);
    let mut extra_sparse = Vec::with_capacity(12);
    state.grid.sample_sparsest_points(
        cavity_limit_x,
        rng.gen_range(0..100_000),
        10,
        &mut extra_sparse,
    );
    for p in extra_sparse {
        if p.x < cavity_limit_x && !cav_pts.iter().any(|&q| q.dist_sq(p) < 45.0 * 45.0) {
            cav_pts.push(p);
        }
    }
    if cav_pts.is_empty() {
        shared.flush_evals(&mut state);
        return None;
    }

    let spec_idx = state.instances[tail_idx].spec_idx;
    let pp = &prep.pieces[spec_idx];
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let n_ang = pp.candidate_angles.len();
    let try_angs = n_ang.min(12) + usize::from(continuous && n_ang > 1);

    let mut best_spot: Option<(f64, RigidTransform, Vec2)> = None;
    let max_accept_raw = 46.0_f64;

    'spot_scan: for ai in 0..try_angs {
        let theta = if ai < n_ang.min(12) {
            pp.candidate_angles[ai]
        } else {
            rng.gen_range(0.0..std::f64::consts::TAU)
        };
        let Some(bounds) = valid_pivot_bounds(prep, spec_idx, theta, cavity_limit_x + pp.bounding_radius)
        else {
            continue;
        };
        let (lx, hx, ly, hy) = bounds;
        for &pt in &cav_pts {
            let target = Vec2::new(
                (pt.x + rng.gen_range(-10.0..10.0)).clamp(lx, hx),
                (pt.y + rng.gen_range(-10.0..10.0)).clamp(ly, hy),
            );
            let tf = RigidTransform::around_pivot(theta, pp.pivot, target);
            let cutoff = best_spot.as_ref().map_or(max_accept_raw, |s| s.0);
            if let Some((raw, _)) = state.eval_piece_raw_bounded(prep, tail_idx, tf, cutoff) {
                best_spot = Some((raw, tf, target));
                if raw == 0.0 {
                    break 'spot_scan;
                }
            }
        }
    }

    let Some((init_raw, win_tf, cav_center)) = best_spot else {
        shared.flush_evals(&mut state);
        return None;
    };

    state.move_piece(prep, tail_idx, win_tf);
    if init_raw == 0.0 && state.total_raw_loss <= 1e-12 {
        shared.flush_evals(&mut state);
        return Some(state.instances);
    }

    // Build localized Active-Subproblem around `cav_center` (14..24 movable pieces; ~700 others frozen!)
    let mut in_neighborhood = vec![false; state.instances.len()];
    let mut active_list: Vec<usize> = Vec::with_capacity(26);
    in_neighborhood[tail_idx] = true;
    active_list.push(tail_idx);

    let mut near: Vec<(f64, usize)> = (0..state.instances.len())
        .filter(|&i| i != tail_idx)
        .filter_map(|i| {
            let d = current_world_pivot(prep, &state.instances[i]).dist(cav_center);
            if d <= 440.0 || state.piece_raw[i] > 0.0 {
                let prio = if state.piece_raw[i] > 0.0 { d * 0.25 } else { d };
                Some((prio, i))
            } else {
                None
            }
        })
        .collect();
    near.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    for &(_, idx) in near.iter().take(18) {
        in_neighborhood[idx] = true;
        active_list.push(idx);
    }

    let is_progress = |insts: &[PlacedInstance]| -> bool {
        let nl = used_length(insts);
        let nm = right_tail_mass(insts, best_len);
        nl + 0.05 < best_len || (nl <= best_len + 1e-3 && nm + 35.0 < best_mass)
    };

    let max_local_steps = 420usize;
    for step in 0..max_local_steps {
        if (step & 31) == 0 && shared.should_stop() {
            break;
        }
        if state.total_raw_loss <= 1e-12 {
            state.recompute_all_losses(prep);
            if state.total_raw_loss <= 1e-12 && is_progress(&state.instances) {
                shared.flush_evals(&mut state);
                return Some(state.instances);
            }
        }

        // Pick colliding piece inside `active_list`; admit 1-hop bumped neighbors within 560 mm up to cap 26
        let mut pick: Option<usize> = None;
        let mut best_w = 0.0_f64;
        for &idx in &active_list {
            let w = state.piece_weighted[idx];
            if w > 0.0 {
                let noisy = w * rng.gen_range(0.75..1.25);
                if noisy > best_w {
                    best_w = noisy;
                    pick = Some(idx);
                }
            }
        }
        if pick.is_none() {
            // Check if a frozen boundary piece got grazed by an active neighbor
            let mut grazed: Option<(f64, usize)> = None;
            for (i, &w) in state.piece_weighted.iter().enumerate() {
                if w > 0.0 && !in_neighborhood[i] {
                    let d = current_world_pivot(prep, &state.instances[i]).dist(cav_center);
                    if grazed.as_ref().is_none_or(|(bw, _)| w > *bw) {
                        grazed = Some((w, i));
                        if active_list.len() < 26 && d <= 580.0 {
                            in_neighborhood[i] = true;
                            active_list.push(i);
                        }
                    }
                }
            }
            pick = grazed.map(|(_, i)| i);
        }
        let Some(p_idx) = pick else {
            state.recompute_all_losses(prep);
            if state.total_raw_loss <= 1e-12 && is_progress(&state.instances) {
                shared.flush_evals(&mut state);
                return Some(state.instances);
            }
            break;
        };

        coordinate_descent_piece(prep, &mut state, p_idx, rng);
        if state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 28.0 {
            simplex_refine_piece(prep, &mut state, p_idx);
        }
        if (step % 10 == 9) && state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 36.0 {
            try_neighbor_push(prep, &mut state, p_idx, rng);
        }
        if step > 0 && (step % 28 == 0) {
            state.update_gls_weights(prep);
        }
    }

    state.recompute_all_losses(prep);
    let ok = state.total_raw_loss <= 1e-12 && is_progress(&state.instances);
    shared.flush_evals(&mut state);
    if ok {
        Some(state.instances)
    } else {
        None
    }
}

fn pick_colliding_piece(state: &LayoutState, rng: &mut StdRng) -> Option<usize> {
    let n = state.instances.len();
    let mut best_idx: Option<usize> = None;
    let mut best_w = 0.0_f64;

    for _ in 0..14 {
        let i = rng.gen_range(0..n);
        let w = state.piece_weighted[i];
        if w > 0.0 {
            let noisy = w * rng.gen_range(0.75..1.25);
            if noisy > best_w {
                best_w = noisy;
                best_idx = Some(i);
            }
        }
    }
    if best_idx.is_some() {
        return best_idx;
    }
    for (i, &w) in state.piece_weighted.iter().enumerate().take(n) {
        if w > 0.0 {
            let noisy = w * rng.gen_range(0.8..1.2);
            if noisy > best_w {
                best_w = noisy;
                best_idx = Some(i);
            }
        }
    }
    best_idx
}

/// Exact rotated-AABB clamped Global Jump: every candidate `(theta, target)` is guaranteed inside
/// `[0, active_length] x [0, W]` (`sheet_boundary_loss == 0.0`), unlocking empty 350..800 mm tails!
fn try_global_jump(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    idx: usize,
    sparse_pts: &[Vec2],
    rng: &mut StdRng,
) {
    let spec_idx = state.instances[idx].spec_idx;
    let pp = &prep.pieces[spec_idx];
    let cur_w = state.piece_weighted[idx];
    if cur_w <= 0.0 {
        return;
    }

    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let n_ang = pp.candidate_angles.len();
    let ang_samples = if n_ang == 1 { 1 } else { 7.min(n_ang) };

    let mut best_tf = state.instances[idx].tf;
    let mut best_w = cur_w;
    #[allow(clippy::type_complexity)]
    let mut top_cand: Option<(f64, Vec2, (f64, f64, f64, f64))> = None;
    let mut top_cand_w = cur_w * 1.45 + 18.0;

    for a_step in 0..ang_samples {
        let theta = if continuous && n_ang > 1 && a_step == ang_samples - 1 {
            rng.gen_range(0.0..std::f64::consts::TAU)
        } else {
            pp.candidate_angles[(idx + a_step * 2) % n_ang]
        };
        let Some((lo_x, hi_x, lo_y, hi_y)) =
            valid_pivot_bounds(prep, spec_idx, theta, state.active_length)
        else {
            continue;
        };

        for &pt in sparse_pts {
            let target = Vec2::new(
                (pt.x + rng.gen_range(-22.0..22.0)).clamp(lo_x, hi_x),
                (pt.y + rng.gen_range(-22.0..22.0)).clamp(lo_y, hi_y),
            );
            let tf = RigidTransform::around_pivot(theta, pp.pivot, target);
            if let Some((raw, w)) = state.eval_piece_at_bounded(prep, idx, tf, top_cand_w) {
                if raw == 0.0 {
                    state.move_piece(prep, idx, tf);
                    return;
                }
                if w + 1e-7 < best_w {
                    best_w = w;
                    best_tf = tf;
                }
                top_cand_w = w;
                top_cand = Some((theta, target, (lo_x, hi_x, lo_y, hi_y)));
            }
        }
    }

    // Quick 2-scale landing slide (`12 mm -> 3.5 mm`) so jumps landing slightly off a pocket wall settle cleanly
    if best_w + 1e-7 >= cur_w {
        if let Some((theta, mut pos, (lx, hx, ly, hy))) = top_cand {
            let mut w_here = top_cand_w;
            for step in [12.0_f64, 3.5_f64] {
                for (dx, dy) in [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)] {
                    let cand_p = Vec2::new((pos.x + dx).clamp(lx, hx), (pos.y + dy).clamp(ly, hy));
                    let tf = RigidTransform::around_pivot(theta, pp.pivot, cand_p);
                    if let Some((raw, w)) = state.eval_piece_at_bounded(prep, idx, tf, w_here - 1e-7)
                    {
                        w_here = w;
                        pos = cand_p;
                        if w + 1e-7 < best_w {
                            best_w = w;
                            best_tf = tf;
                        }
                        if raw == 0.0 {
                            state.move_piece(prep, idx, tf);
                            return;
                        }
                    }
                }
            }
        }
    }

    if best_w + 1e-7 < cur_w {
        state.move_piece(prep, idx, best_tf);
    }
}

/// Non-local Sparrow explode/teleport escape: boosts GLS weights on the stuck piece's current trap,
/// then relocates it to the minimum-raw-loss sparse position >= 60 mm away and settles via coordinate descent.
fn try_nonlocal_teleport(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    idx: usize,
    sparse_pts: &[Vec2],
    rng: &mut StdRng,
) {
    let spec_idx = state.instances[idx].spec_idx;
    let pp = &prep.pieces[spec_idx];
    let cur_piv = current_world_pivot(prep, &state.instances[idx]);
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let n_ang = pp.candidate_angles.len();
    let ang_samples = if n_ang == 1 { 1 } else { 6.min(n_ang) };

    let mut best_raw = f64::INFINITY;
    let mut best_tf: Option<RigidTransform> = None;

    for a_step in 0..ang_samples {
        let theta = if continuous && n_ang > 1 && a_step == ang_samples - 1 {
            rng.gen_range(0.0..std::f64::consts::TAU)
        } else {
            pp.candidate_angles[(idx + a_step * 3 + rng.gen_range(0..n_ang)) % n_ang]
        };
        let Some((lo_x, hi_x, lo_y, hi_y)) =
            valid_pivot_bounds(prep, spec_idx, theta, state.active_length)
        else {
            continue;
        };
        for &pt in sparse_pts.iter().take(10) {
            let target = Vec2::new(
                (pt.x + rng.gen_range(-25.0..25.0)).clamp(lo_x, hi_x),
                (pt.y + rng.gen_range(-25.0..25.0)).clamp(lo_y, hi_y),
            );
            if target.dist_sq(cur_piv) < 60.0 * 60.0 {
                continue;
            }
            let tf = RigidTransform::around_pivot(theta, pp.pivot, target);
            if let Some((raw, _)) = state.eval_piece_raw_bounded(prep, idx, tf, best_raw) {
                best_raw = raw;
                best_tf = Some(tf);
                if raw == 0.0 {
                    break;
                }
            }
        }
        if best_raw == 0.0 {
            break;
        }
    }

    if let Some(tf) = best_tf {
        if best_raw <= state.piece_raw[idx] * 1.35 + 14.0 {
            state.move_piece(prep, idx, tf);
            if state.piece_raw[idx] > 0.0 {
                coordinate_descent_piece(prep, state, idx, rng);
            }
        }
    }
}

/// Two-Phase Coarse-to-Fine Continuous Coordinate Descent on `(x, y, theta)`:
/// - Coarse fast phase (`raw > 10.0`): 4 cardinal directions + 2 angle steps (~22 evals)
/// - Fine precision phase (`raw <= 10.0`): 8 directions + 4 angle steps down to `(0.04 mm, 0.018 deg)`.
fn coordinate_descent_piece(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    idx: usize,
    rng: &mut StdRng,
) {
    let spec_idx = state.instances[idx].spec_idx;
    let pp = &prep.pieces[spec_idx];
    let can_rotate = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous)
        && pp.candidate_angles.len() > 1;

    let mut center = current_world_pivot(prep, &state.instances[idx]);
    let mut theta = state.instances[idx].tf.theta;
    let mut cur_raw = state.piece_raw[idx];
    let mut cur_w = state.piece_weighted[idx];
    let mut best_tf = state.instances[idx].tf;
    let mut changed = false;

    let mut bounds = valid_pivot_bounds(prep, spec_idx, theta, state.active_length);

    // Medium random local kick (exact-AABB clamped!)
    {
        let kick_ang = if can_rotate {
            theta + rng.gen_range(-0.45..0.45)
        } else {
            theta
        };
        if let Some((lx, hx, ly, hy)) =
            valid_pivot_bounds(prep, spec_idx, kick_ang, state.active_length)
        {
            let kick_pos = Vec2::new(
                (center.x + rng.gen_range(-70.0..70.0)).clamp(lx, hx),
                (center.y + rng.gen_range(-70.0..70.0)).clamp(ly, hy),
            );
            let ktf = RigidTransform::around_pivot(kick_ang, pp.pivot, kick_pos);
            if let Some((kraw, kw)) = state.eval_piece_at_bounded(prep, idx, ktf, cur_w - 1e-7) {
                cur_w = kw;
                cur_raw = kraw;
                center = kick_pos;
                theta = kick_ang;
                bounds = Some((lx, hx, ly, hy));
                best_tf = ktf;
                changed = true;
                if cur_raw == 0.0 {
                    state.move_piece(prep, idx, best_tf);
                    return;
                }
            }
        }
    }

    // Phase 1: Coarse fast descent when deeply overlapping (`cur_raw > 10.0`)
    const COARSE_SCALES: [(f64, f64); 3] = [(36.0, 0.25), (11.0, 0.085), (3.0, 0.025)];
    if cur_raw > 10.0 {
        for &(step_xy, step_ang) in &COARSE_SCALES {
            if cur_raw <= 10.0 {
                break;
            }
            for _pass in 0..2 {
                let mut improved = false;
                for (dx, dy) in [(step_xy, 0.0), (-step_xy, 0.0), (0.0, step_xy), (0.0, -step_xy)] {
                    let mut cand_c = Vec2::new(center.x + dx, center.y + dy);
                    if let Some((lx, hx, ly, hy)) = bounds {
                        cand_c.x = cand_c.x.clamp(lx, hx);
                        cand_c.y = cand_c.y.clamp(ly, hy);
                    }
                    let tf = RigidTransform::around_pivot(theta, pp.pivot, cand_c);
                    if let Some((raw, w)) = state.eval_piece_at_bounded(prep, idx, tf, cur_w - 1e-7)
                    {
                        cur_w = w;
                        cur_raw = raw;
                        center = cand_c;
                        best_tf = tf;
                        improved = true;
                        changed = true;
                        if raw == 0.0 {
                            state.move_piece(prep, idx, best_tf);
                            return;
                        }
                    }
                }
                if can_rotate {
                    for da in [step_ang, -step_ang] {
                        let cand_a = theta + da;
                        let Some((lx, hx, ly, hy)) =
                            valid_pivot_bounds(prep, spec_idx, cand_a, state.active_length)
                        else {
                            continue;
                        };
                        let clamped_c = Vec2::new(center.x.clamp(lx, hx), center.y.clamp(ly, hy));
                        let tf = RigidTransform::around_pivot(cand_a, pp.pivot, clamped_c);
                        if let Some((raw, w)) =
                            state.eval_piece_at_bounded(prep, idx, tf, cur_w - 1e-7)
                        {
                            cur_w = w;
                            cur_raw = raw;
                            theta = cand_a;
                            center = clamped_c;
                            bounds = Some((lx, hx, ly, hy));
                            best_tf = tf;
                            improved = true;
                            changed = true;
                            if raw == 0.0 {
                                state.move_piece(prep, idx, best_tf);
                                return;
                            }
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
        }
    }

    // Phase 2: Fine precision 8-way + hull-tangent slide + continuous angle descent (`cur_raw <= 12.0`)
    const FINE_SCALES: [(f64, f64); 4] = [
        (2.8, 0.024),
        (0.8, 0.0065),
        (0.2, 0.0016),
        (0.04, 0.00032),
    ];
    if cur_raw <= 12.0 {
        let has_poly_edge = pp.candidate_angles.len() > 1;
        let base_edge_ang = pp.candidate_angles[0];
        for &(step_xy, step_ang) in &FINE_SCALES {
            if cur_w <= 0.0 {
                break;
            }
            for _pass in 0..3 {
                let mut improved = false;
                let (tsin, tcos) = (theta - base_edge_ang).sin_cos();
                let mut dirs = [(0.0_f64, 0.0_f64); 12];
                dirs[0] = (step_xy, 0.0);
                dirs[1] = (-step_xy, 0.0);
                dirs[2] = (0.0, step_xy);
                dirs[3] = (0.0, -step_xy);
                let diag = step_xy * std::f64::consts::FRAC_1_SQRT_2;
                dirs[4] = (diag, diag);
                dirs[5] = (-diag, diag);
                dirs[6] = (diag, -diag);
                dirs[7] = (-diag, -diag);
                let n_dirs = if has_poly_edge {
                    dirs[8] = (step_xy * tcos, step_xy * tsin);
                    dirs[9] = (-step_xy * tcos, -step_xy * tsin);
                    dirs[10] = (-step_xy * tsin, step_xy * tcos);
                    dirs[11] = (step_xy * tsin, -step_xy * tcos);
                    12
                } else {
                    8
                };

                for &(dx, dy) in &dirs[..n_dirs] {
                    let mut cand_c = Vec2::new(center.x + dx, center.y + dy);
                    if let Some((lx, hx, ly, hy)) = bounds {
                        cand_c.x = cand_c.x.clamp(lx, hx);
                        cand_c.y = cand_c.y.clamp(ly, hy);
                    }
                    let tf = RigidTransform::around_pivot(theta, pp.pivot, cand_c);
                    if let Some((raw, w)) = state.eval_piece_at_bounded(prep, idx, tf, cur_w - 1e-8)
                    {
                        cur_w = w;
                        center = cand_c;
                        best_tf = tf;
                        improved = true;
                        changed = true;
                        if raw == 0.0 {
                            state.move_piece(prep, idx, best_tf);
                            return;
                        }
                    }
                }

                if can_rotate {
                    for da in [step_ang, -step_ang, step_ang * 2.2, -step_ang * 2.2] {
                        let cand_a = theta + da;
                        let Some((lx, hx, ly, hy)) =
                            valid_pivot_bounds(prep, spec_idx, cand_a, state.active_length)
                        else {
                            continue;
                        };
                        let clamped_c = Vec2::new(center.x.clamp(lx, hx), center.y.clamp(ly, hy));
                        let tf = RigidTransform::around_pivot(cand_a, pp.pivot, clamped_c);
                        if let Some((raw, w)) =
                            state.eval_piece_at_bounded(prep, idx, tf, cur_w - 1e-8)
                        {
                            cur_w = w;
                            theta = cand_a;
                            center = clamped_c;
                            bounds = Some((lx, hx, ly, hy));
                            best_tf = tf;
                            improved = true;
                            changed = true;
                            if raw == 0.0 {
                                state.move_piece(prep, idx, best_tf);
                                return;
                            }
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
        }
    }

    if changed {
        state.move_piece(prep, idx, best_tf);
    }
}

/// Zero-allocation 3D Nelder-Mead Simplex on `(x, y, theta)` for simultaneous rotation + translation
/// along slanted garment edges where axis-by-axis coordinate descent locks up.
fn simplex_refine_piece(prep: &PreparedProblem, state: &mut LayoutState, idx: usize) {
    let cur_raw0 = state.piece_raw[idx];
    if cur_raw0 <= 1e-12 || cur_raw0 > 30.0 {
        return;
    }
    let spec_idx = state.instances[idx].spec_idx;
    let pp = &prep.pieces[spec_idx];
    let can_rotate = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous)
        && pp.candidate_angles.len() > 1;
    let p0 = current_world_pivot(prep, &state.instances[idx]);
    let t0 = state.instances[idx].tf.theta;
    let step_xy = (cur_raw0 * 0.45).clamp(1.2, 6.5);
    let step_ang = if can_rotate {
        (cur_raw0 * 0.0035).clamp(0.008, 0.052)
    } else {
        0.0
    };

    let eval_pt = |pt: [f64; 3], st: &mut LayoutState, cutoff_w: f64| -> (f64, f64, RigidTransform) {
        let ang = if can_rotate { pt[2] } else { t0 };
        let Some((lx, hx, ly, hy)) = valid_pivot_bounds(prep, spec_idx, ang, st.active_length)
        else {
            return (
                f64::INFINITY,
                f64::INFINITY,
                RigidTransform::around_pivot(t0, pp.pivot, p0),
            );
        };
        let c = Vec2::new(pt[0].clamp(lx, hx), pt[1].clamp(ly, hy));
        let tf = RigidTransform::around_pivot(ang, pp.pivot, c);
        if let Some((raw, w)) = st.eval_piece_at_bounded(prep, idx, tf, cutoff_w) {
            (raw, w, tf)
        } else {
            (f64::INFINITY, f64::INFINITY, tf)
        }
    };

    let init_w = state.piece_weighted[idx];
    let mut verts: [[f64; 3]; 4] = [
        [p0.x, p0.y, t0],
        [p0.x - step_xy, p0.y + 0.35 * step_xy, t0],
        [p0.x + 0.35 * step_xy, p0.y - step_xy, t0],
        [
            p0.x - 0.4 * step_xy,
            p0.y - 0.4 * step_xy,
            t0 + if can_rotate { step_ang } else { 0.0 },
        ],
    ];
    let mut vals: [(f64, f64, RigidTransform); 4] = [
        (cur_raw0, init_w, state.instances[idx].tf),
        (f64::INFINITY, f64::INFINITY, state.instances[idx].tf),
        (f64::INFINITY, f64::INFINITY, state.instances[idx].tf),
        (f64::INFINITY, f64::INFINITY, state.instances[idx].tf),
    ];
    let generous_cap = init_w * 2.5 + 35.0;
    for k in 1..4 {
        vals[k] = eval_pt(verts[k], state, generous_cap);
        if vals[k].0 == 0.0 {
            state.move_piece(prep, idx, vals[k].2);
            return;
        }
    }

    for _iter in 0..18 {
        // Insertion-sort 4 simplex vertices by weighted loss ascending
        for i in 1..4 {
            let mut j = i;
            while j > 0 && vals[j].1 < vals[j - 1].1 {
                vals.swap(j, j - 1);
                verts.swap(j, j - 1);
                j -= 1;
            }
        }
        if !vals[0].1.is_finite() {
            break;
        }
        let spread = (verts[3][0] - verts[0][0]).abs()
            + (verts[3][1] - verts[0][1]).abs()
            + (verts[3][2] - verts[0][2]).abs() * 80.0;
        if spread < 0.035 {
            break;
        }

        let centroid = [
            (verts[0][0] + verts[1][0] + verts[2][0]) / 3.0,
            (verts[0][1] + verts[1][1] + verts[2][1]) / 3.0,
            (verts[0][2] + verts[1][2] + verts[2][2]) / 3.0,
        ];
        let worst_w = vals[3].1.min(generous_cap);

        // Reflection (`alpha = 1.0`)
        let xr = [
            2.0 * centroid[0] - verts[3][0],
            2.0 * centroid[1] - verts[3][1],
            2.0 * centroid[2] - verts[3][2],
        ];
        let vr = eval_pt(xr, state, worst_w);
        if vr.0 == 0.0 {
            state.move_piece(prep, idx, vr.2);
            return;
        }
        if vr.1 < vals[0].1 {
            // Expansion (`gamma = 1.85`)
            let xe = [
                centroid[0] + 1.85 * (xr[0] - centroid[0]),
                centroid[1] + 1.85 * (xr[1] - centroid[1]),
                centroid[2] + 1.85 * (xr[2] - centroid[2]),
            ];
            let ve = eval_pt(xe, state, vr.1);
            if ve.0 == 0.0 {
                state.move_piece(prep, idx, ve.2);
                return;
            }
            if ve.1 < vr.1 {
                verts[3] = xe;
                vals[3] = ve;
            } else {
                verts[3] = xr;
                vals[3] = vr;
            }
            continue;
        }
        if vr.1 < vals[2].1 {
            verts[3] = xr;
            vals[3] = vr;
            continue;
        }

        // Contraction (`rho = 0.5`)
        let base_pt = if vr.1 < vals[3].1 { xr } else { verts[3] };
        let xc = [
            0.5 * (centroid[0] + base_pt[0]),
            0.5 * (centroid[1] + base_pt[1]),
            0.5 * (centroid[2] + base_pt[2]),
        ];
        let vc = eval_pt(xc, state, worst_w);
        if vc.0 == 0.0 {
            state.move_piece(prep, idx, vc.2);
            return;
        }
        if vc.1 < vals[3].1 {
            verts[3] = xc;
            vals[3] = vc;
        } else {
            // Shrink toward best vertex `verts[0]`
            for k in 1..4 {
                verts[k] = [
                    0.5 * (verts[0][0] + verts[k][0]),
                    0.5 * (verts[0][1] + verts[k][1]),
                    0.5 * (verts[0][2] + verts[k][2]),
                ];
                vals[k] = eval_pt(verts[k], state, generous_cap);
                if vals[k].0 == 0.0 {
                    state.move_piece(prep, idx, vals[k].2);
                    return;
                }
            }
        }
    }

    for i in 1..4 {
        if vals[i].1 < vals[0].1 {
            vals.swap(0, i);
        }
    }
    if vals[0].1 + 1e-8 < init_w {
        state.move_piece(prep, idx, vals[0].2);
    }
}

/// Nudges a single blocking neighbor of `idx` into adjacent slack, then refines `idx`
/// to propagate right-to-left compression waves across tightly packed columns.
fn try_neighbor_push(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    idx: usize,
    rng: &mut StdRng,
) {
    let mut cands = Vec::with_capacity(16);
    let qbox = state.instances[idx].aabb.expanded(STAGE2_SAFE_GAP);
    state.grid.query(qbox, idx, &mut cands);
    let mut blocker: Option<(f64, usize)> = None;
    for &nb in &cands {
        let pl = crate::solver::loss::raw_pair_loss(
            &state.instances[idx],
            &state.instances[nb],
            prep,
        );
        if pl > 0.0 && blocker.as_ref().is_none_or(|(bp, _)| pl > *bp) {
            blocker = Some((pl, nb));
        }
    }
    let Some((_, nb)) = blocker else {
        return;
    };

    let loss_before = state.total_raw_loss;
    let tf_idx_old = state.instances[idx].tf;
    let tf_nb_old = state.instances[nb].tf;
    let piv_idx = current_world_pivot(prep, &state.instances[idx]);
    let piv_nb = current_world_pivot(prep, &state.instances[nb]);
    let mut push_dir = piv_nb - piv_idx;
    let d_norm = push_dir.norm();
    push_dir = if d_norm > 1e-3 {
        push_dir * (1.0 / d_norm)
    } else {
        Vec2::new(-1.0, 0.0)
    };

    let nb_spec = state.instances[nb].spec_idx;
    let nb_theta = tf_nb_old.theta;
    if let Some((lx, hx, ly, hy)) = valid_pivot_bounds(prep, nb_spec, nb_theta, state.active_length)
    {
        let pushed_pos = Vec2::new(
            (piv_nb.x + push_dir.x * 7.5 - 3.0).clamp(lx, hx),
            (piv_nb.y + push_dir.y * 7.5).clamp(ly, hy),
        );
        let ptf = RigidTransform::around_pivot(nb_theta, prep.pieces[nb_spec].pivot, pushed_pos);
        state.move_piece(prep, nb, ptf);
        coordinate_descent_piece(prep, state, nb, rng);
        if state.piece_raw[nb] > 0.0 && state.piece_raw[nb] <= 24.0 {
            simplex_refine_piece(prep, state, nb);
        }
        coordinate_descent_piece(prep, state, idx, rng);
        if state.piece_raw[idx] > 0.0 && state.piece_raw[idx] <= 24.0 {
            simplex_refine_piece(prep, state, idx);
        }
        if state.total_raw_loss + 1e-5 < loss_before {
            return;
        }
        state.move_piece(prep, nb, tf_nb_old);
        state.move_piece(prep, idx, tf_idx_old);
    }
}

#[inline]
fn can_flip_180(prep: &PreparedProblem, spec_idx: usize, theta: f64) -> bool {
    if prep.pieces[spec_idx].candidate_angles.len() <= 1 {
        return false;
    }
    match &prep.problem.constraints.rotation {
        RotationPolicy::Continuous => true,
        RotationPolicy::AllowedAnglesRad(angs) => {
            let target = (theta + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU);
            angs.iter().any(|&a| {
                let d = (a - target).abs().rem_euclid(std::f64::consts::TAU);
                d < 0.02 || (std::f64::consts::TAU - d) < 0.02
            })
        }
    }
}

fn try_swap_escape(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    idx: usize,
    rng: &mut StdRng,
) {
    let n = state.instances.len();
    if n < 2 {
        return;
    }
    let spec_a = state.instances[idx].spec_idx;
    let r_a = prep.pieces[spec_a].bounding_radius;
    let tf_a_old = state.instances[idx].tf;
    let piv_a_world = current_world_pivot(prep, &state.instances[idx]);
    let loss_before = state.total_raw_loss;
    let flip_a_ok = can_flip_180(prep, spec_a, tf_a_old.theta);

    for _ in 0..8 {
        let j = rng.gen_range(0..n);
        let spec_b = state.instances[j].spec_idx;
        if j == idx || spec_b == spec_a {
            continue;
        }
        let r_b = prep.pieces[spec_b].bounding_radius;
        if (r_a - r_b).abs() > r_a.max(r_b) * 0.45 {
            continue;
        }
        let tf_b_old = state.instances[j].tf;
        let piv_b_world = current_world_pivot(prep, &state.instances[j]);
        let flip_b_ok = can_flip_180(prep, spec_b, tf_b_old.theta);

        let mut best_pair: Option<(f64, RigidTransform, RigidTransform)> = None;
        for &(fa, fb) in &[(false, false), (true, true), (true, false), (false, true)] {
            if (fa && !flip_a_ok) || (fb && !flip_b_ok) {
                continue;
            }
            let ang_a = if fa {
                (tf_a_old.theta + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            } else {
                tf_a_old.theta
            };
            let ang_b = if fb {
                (tf_b_old.theta + std::f64::consts::PI).rem_euclid(std::f64::consts::TAU)
            } else {
                tf_b_old.theta
            };
            let Some((lxa, hxa, lya, hya)) =
                valid_pivot_bounds(prep, spec_a, ang_a, state.active_length)
            else {
                continue;
            };
            let Some((lxb, hxb, lyb, hyb)) =
                valid_pivot_bounds(prep, spec_b, ang_b, state.active_length)
            else {
                continue;
            };

            let new_tf_a = RigidTransform::around_pivot(
                ang_a,
                prep.pieces[spec_a].pivot,
                Vec2::new(piv_b_world.x.clamp(lxa, hxa), piv_b_world.y.clamp(lya, hya)),
            );
            let new_tf_b = RigidTransform::around_pivot(
                ang_b,
                prep.pieces[spec_b].pivot,
                Vec2::new(piv_a_world.x.clamp(lxb, hxb), piv_a_world.y.clamp(lyb, hyb)),
            );

            state.move_piece(prep, idx, new_tf_a);
            state.move_piece(prep, j, new_tf_b);
            let cur_loss = state.total_raw_loss;
            if cur_loss + 1e-5 < loss_before
                && best_pair.as_ref().is_none_or(|(bl, _, _)| cur_loss < *bl)
            {
                best_pair = Some((cur_loss, new_tf_a, new_tf_b));
            }
        }

        if let Some((_, win_a, win_b)) = best_pair {
            state.move_piece(prep, idx, win_a);
            state.move_piece(prep, j, win_b);
            return;
        }
        state.move_piece(prep, idx, tf_a_old);
        state.move_piece(prep, j, tf_b_old);
    }
}

/// Breaks crystal-lattice jams during `StripShrink` / `LatticeSeed` compaction via:
/// 1) 90-deg orthogonal rotation trial on colliding/right-frontier pieces (pure rotation, never mirrored).
/// 2) Collective horizontal sub-row nudge (`2..8` same-spec pieces on the same Y-row sliding together into seam slack).
fn try_crystal_row_and_tail_morph(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    idx: usize,
    rng: &mut StdRng,
) {
    let n = state.instances.len();
    if n < 2 {
        return;
    }
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);

    // Part A: 90-deg orthogonal morph on `idx` when near right tail or heavily overlapping
    if continuous
        && (state.instances[idx].aabb.max_x > state.active_length - 650.0
            || state.piece_raw[idx] > 18.0)
    {
        let spec = state.instances[idx].spec_idx;
        let old_tf = state.instances[idx].tf;
        let piv = current_world_pivot(prep, &state.instances[idx]);
        let before_raw = state.total_raw_loss;
        let mut best_orth: Option<(f64, RigidTransform)> = None;
        for &d_ang in &[
            std::f64::consts::FRAC_PI_2,
            3.0 * std::f64::consts::FRAC_PI_2,
        ] {
            let th = (old_tf.theta + d_ang).rem_euclid(std::f64::consts::TAU);
            let Some((lx, hx, ly, hy)) = valid_pivot_bounds(prep, spec, th, state.active_length)
            else {
                continue;
            };
            for &(ox, oy) in &[
                (0.0, 0.0),
                (-28.0, 0.0),
                (0.0, 32.0),
                (0.0, -32.0),
                (-56.0, 18.0),
            ] {
                let target = Vec2::new((piv.x + ox).clamp(lx, hx), (piv.y + oy).clamp(ly, hy));
                let cand_tf = RigidTransform::around_pivot(th, prep.pieces[spec].pivot, target);
                state.move_piece(prep, idx, cand_tf);
                if state.total_raw_loss + 1e-4 < before_raw
                    && best_orth.as_ref().is_none_or(|(bl, _)| state.total_raw_loss < *bl)
                {
                    best_orth = Some((state.total_raw_loss, cand_tf));
                }
            }
        }
        if let Some((_, win_tf)) = best_orth {
            state.move_piece(prep, idx, win_tf);
            if state.piece_raw[idx] > 0.0 {
                coordinate_descent_piece(prep, state, idx, rng);
            }
            return;
        }
        state.move_piece(prep, idx, old_tf);
    }

    // Part B: Collective horizontal sub-row shift (`2..8` same-spec pieces sharing `idx`'s row)
    let spec = state.instances[idx].spec_idx;
    let base_box = state.instances[idx].aabb;
    let base_cy = 0.5 * (base_box.min_y + base_box.max_y);
    let base_cx = 0.5 * (base_box.min_x + base_box.max_x);
    let y_tol = (base_box.height() * 0.42).max(16.0);

    let mut row_members: Vec<(usize, RigidTransform)> = Vec::with_capacity(8);
    row_members.push((idx, state.instances[idx].tf));
    for (j, inst) in state.instances.iter().enumerate() {
        if j == idx || inst.spec_idx != spec {
            continue;
        }
        let cy = 0.5 * (inst.aabb.min_y + inst.aabb.max_y);
        let cx = 0.5 * (inst.aabb.min_x + inst.aabb.max_x);
        if (cy - base_cy).abs() <= y_tol && (cx - base_cx).abs() <= 680.0 {
            row_members.push((j, inst.tf));
            if row_members.len() >= 8 {
                break;
            }
        }
    }
    if row_members.len() < 2 {
        return;
    }

    let loss_before = state.total_raw_loss;
    let shifts = [
        Vec2::new(-18.0, 0.0),
        Vec2::new(-38.0, 0.0),
        Vec2::new(-14.0, 10.0),
        Vec2::new(-14.0, -10.0),
        Vec2::new(16.0, 0.0),
    ];
    for delta in shifts {
        let mut all_in_bounds = true;
        for &(m_idx, old_tf) in &row_members {
            let m_spec = state.instances[m_idx].spec_idx;
            let piv = old_tf.apply(prep.pieces[m_spec].pivot) + delta;
            let Some((lx, hx, ly, hy)) =
                valid_pivot_bounds(prep, m_spec, old_tf.theta, state.active_length)
            else {
                all_in_bounds = false;
                break;
            };
            if piv.x < lx || piv.x > hx || piv.y < ly || piv.y > hy {
                all_in_bounds = false;
                break;
            }
        }
        if !all_in_bounds {
            continue;
        }
        for &(m_idx, old_tf) in &row_members {
            let m_spec = state.instances[m_idx].spec_idx;
            let piv = old_tf.apply(prep.pieces[m_spec].pivot) + delta;
            let ntf = RigidTransform::around_pivot(old_tf.theta, prep.pieces[m_spec].pivot, piv);
            state.move_piece(prep, m_idx, ntf);
        }
        if state.total_raw_loss + 1e-4 < loss_before {
            return;
        }
        for &(m_idx, old_tf) in &row_members {
            state.move_piece(prep, m_idx, old_tf);
        }
    }
}

/// Coupled-pair rigid shift & micro-rotation: keeps docked `180°` self-pairs and chiral `(A+B)` peer pairs
/// moving together as an 85%-fill rigid unit during `StripShrink` instead of tearing them into colliding hooks.
fn try_coupled_pair_move(
    prep: &PreparedProblem,
    state: &mut LayoutState,
    idx: usize,
    rng: &mut StdRng,
) {
    let spec_a = state.instances[idx].spec_idx;
    let th_a = state.instances[idx].tf.theta;
    let mut cands = Vec::with_capacity(16);
    state
        .grid
        .query(state.instances[idx].aabb.expanded(8.0), idx, &mut cands);

    let mut partner: Option<usize> = None;
    let mut best_d = f64::INFINITY;
    for &nb in &cands {
        if state.piece_raw[nb] > 38.0 {
            continue;
        }
        let spec_b = state.instances[nb].spec_idx;
        let th_b = state.instances[nb].tf.theta;
        let is_180_self = spec_b == spec_a && {
            let d = (th_a - th_b).abs().rem_euclid(std::f64::consts::TAU);
            (d - std::f64::consts::PI).abs() < 0.14
        };
        let is_peer = spec_b != spec_a
            && prep
                .peer_pairs
                .iter()
                .any(|p| (p.spec_a == spec_a && p.spec_b == spec_b) || (p.spec_a == spec_b && p.spec_b == spec_a));
        if !is_180_self && !is_peer {
            continue;
        }
        let dist = crate::solver::exact_instances_dist_upto(
            &state.instances[idx],
            &state.instances[nb],
            prep,
            6.5,
        );
        if dist <= 5.5 && dist < best_d {
            best_d = dist;
            partner = Some(nb);
        }
    }
    let Some(nb) = partner else {
        return;
    };

    let spec_b = state.instances[nb].spec_idx;
    let tf_a0 = state.instances[idx].tf;
    let tf_b0 = state.instances[nb].tf;
    let piv_a0 = current_world_pivot(prep, &state.instances[idx]);
    let piv_b0 = current_world_pivot(prep, &state.instances[nb]);
    let loss_before = state.total_raw_loss;
    let continuous = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);

    let deltas = [
        (Vec2::new(-18.0, 0.0), 0.0_f64),
        (Vec2::new(-36.0, 0.0), 0.0),
        (Vec2::new(16.0, 0.0), 0.0),
        (Vec2::new(-10.0, -18.0), 0.0),
        (Vec2::new(-10.0, 18.0), 0.0),
        (Vec2::new(0.0, -22.0), 0.0),
        (Vec2::new(0.0, 22.0), 0.0),
        (
            Vec2::new(-8.0, 0.0),
            if continuous { 0.028 } else { 0.0 },
        ),
        (
            Vec2::new(-8.0, 0.0),
            if continuous { -0.028 } else { 0.0 },
        ),
    ];

    let mid_piv = (piv_a0 + piv_b0) * 0.5;
    let mut best_tfs: Option<(f64, RigidTransform, RigidTransform)> = None;
    for &(shift, drot) in &deltas {
        let na_th = (tf_a0.theta + drot).rem_euclid(std::f64::consts::TAU);
        let nb_th = (tf_b0.theta + drot).rem_euclid(std::f64::consts::TAU);
        let Some((lxa, hxa, lya, hya)) =
            valid_pivot_bounds(prep, spec_a, na_th, state.active_length)
        else {
            continue;
        };
        let Some((lxb, hxb, lyb, hyb)) =
            valid_pivot_bounds(prep, spec_b, nb_th, state.active_length)
        else {
            continue;
        };
        let (s, c) = drot.sin_cos();
        let rot_pt = |p: Vec2| -> Vec2 {
            let d = p - mid_piv;
            mid_piv + Vec2::new(c * d.x - s * d.y, s * d.x + c * d.y) + shift
        };
        let pa = rot_pt(piv_a0);
        let pb = rot_pt(piv_b0);
        if pa.x < lxa || pa.x > hxa || pa.y < lya || pa.y > hya {
            continue;
        }
        if pb.x < lxb || pb.x > hxb || pb.y < lyb || pb.y > hyb {
            continue;
        }
        let tfa = RigidTransform::around_pivot(na_th, prep.pieces[spec_a].pivot, pa);
        let tfb = RigidTransform::around_pivot(nb_th, prep.pieces[spec_b].pivot, pb);
        state.move_piece(prep, idx, tfa);
        state.move_piece(prep, nb, tfb);
        if state.total_raw_loss + 1e-4 < loss_before
            && best_tfs.as_ref().is_none_or(|(bl, _, _)| state.total_raw_loss < *bl)
        {
            best_tfs = Some((state.total_raw_loss, tfa, tfb));
        }
    }

    if let Some((_, win_a, win_b)) = best_tfs {
        state.move_piece(prep, idx, win_a);
        state.move_piece(prep, nb, win_b);
        if state.piece_raw[idx] > 0.0 {
            coordinate_descent_piece(prep, state, idx, rng);
        }
        if state.piece_raw[nb] > 0.0 {
            coordinate_descent_piece(prep, state, nb, rng);
        }
    } else {
        state.move_piece(prep, idx, tf_a0);
        state.move_piece(prep, nb, tf_b0);
    }
}

fn ruin_and_recreate_hotspot(
    prep: &PreparedProblem,
    lattice_cells: &crate::solver::lattice::LatticeCellSets,
    state: &mut LayoutState,
    sparse_pts: &mut Vec<Vec2>,
    rng: &mut StdRng,
    shared: &LevelShared,
) {
    let Some(hot_idx) = pick_colliding_piece(state, rng) else {
        return;
    };
    let loss_before = state.total_raw_loss;
    let saved_tfs: Vec<RigidTransform> = state.instances.iter().map(|i| i.tf).collect();

    let hot_center = current_world_pivot(prep, &state.instances[hot_idx]);
    let half_w = rng.gen_range(240.0..380.0);
    let mut in_strip: Vec<(f64, usize)> = state
        .instances
        .iter()
        .enumerate()
        .filter_map(|(i, inst)| {
            let p = current_world_pivot(prep, inst);
            let dx = (p.x - hot_center.x).abs();
            if dx <= half_w {
                let bias = if state.piece_raw[i] > 0.0 { 0.28 } else { 1.0 };
                Some(((dx + (p.y - hot_center.y).abs() * 0.35) * bias, i))
            } else {
                None
            }
        })
        .collect();
    in_strip.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    let cap = rng.gen_range(8..=20).min(state.instances.len());
    let mut ruined: Vec<usize> = if in_strip.len() >= 4 {
        in_strip.into_iter().take(cap).map(|(_, i)| i).collect()
    } else {
        let mut dists: Vec<(f64, usize)> = state
            .instances
            .iter()
            .enumerate()
            .map(|(i, inst)| {
                let d = current_world_pivot(prep, inst).dist(hot_center);
                let bias = if state.piece_raw[i] > 0.0 { 0.32 } else { 1.0 };
                (d * bias, i)
            })
            .collect();
        dists.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
        dists
            .into_iter()
            .take(cap.min(12))
            .map(|(_, i)| i)
            .collect()
    };

    // Attempt 1: V9 Exact Continuous Skyline + MacroBrick Window Recreation (`0.0` overlap against clean background!)
    let mut is_ruined = vec![false; state.instances.len()];
    for &ri in &ruined {
        is_ruined[ri] = true;
    }
    let mut fixed_obs = Vec::with_capacity(state.instances.len().saturating_sub(ruined.len()));
    for (idx, inst) in state.instances.iter().enumerate() {
        if !is_ruined[idx] && state.piece_raw[idx] <= 1e-9 {
            fixed_obs.push(inst.clone());
        }
    }
    let ruined_items: Vec<(usize, usize, usize)> = ruined
        .iter()
        .map(|&ri| (ri, state.instances[ri].spec_idx, state.instances[ri].set_id))
        .collect();
    let x_lo = (hot_center.x - half_w - 60.0).max(0.0);
    let sky_dl = (Instant::now() + Duration::from_millis(95)).min(shared.hard_deadline);
    if let Some(repacked) = crate::solver::strip_pack::recreate_window_skyline(
        prep,
        lattice_cells,
        &fixed_obs,
        &ruined_items,
        x_lo,
        state.active_length,
        STAGE2_SAFE_GAP,
        rng.gen_range(0..6),
        sky_dl,
    ) {
        for (st_idx, inst) in repacked {
            state.move_piece(prep, st_idx, inst.tf);
            if state.piece_raw[st_idx] > 0.0 {
                coordinate_descent_piece(prep, state, st_idx, rng);
            }
        }
        state.recompute_all_losses(prep);
        if state.total_raw_loss <= loss_before * 1.08 + 8.0 {
            return;
        }
        for (idx, &tf) in saved_tfs.iter().enumerate() {
            state.move_piece(prep, idx, tf);
        }
    }

    // Attempt 2: Full-height `3 x 7` structured window grid + sparse cavity sampling + rollback guard
    ruined.sort_by(|&a, &b| {
        let area_a = prep.pieces[state.instances[a].spec_idx].area;
        let area_b = prep.pieces[state.instances[b].spec_idx].area;
        area_b.partial_cmp(&area_a).unwrap()
    });
    for &p_idx in &ruined {
        state.grid.remove(p_idx);
    }
    state.recompute_all_losses(prep);

    state.grid.sample_sparsest_points(
        state.active_length,
        rng.gen_range(0..100_000),
        ruined.len() + 8,
        sparse_pts,
    );

    for (rank, &p_idx) in ruined.iter().enumerate() {
        if shared.should_stop() {
            for (idx, &tf) in saved_tfs.iter().enumerate() {
                state.move_piece(prep, idx, tf);
            }
            return;
        }
        let spec_idx = state.instances[p_idx].spec_idx;
        let pp = &prep.pieces[spec_idx];

        let mut best_tf = state.instances[p_idx].tf;
        let mut best_raw = f64::INFINITY;
        let ang_tries = pp.candidate_angles.len().clamp(1, 6);
        for a_try in 0..ang_tries {
            let theta = if matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous)
                && pp.candidate_angles.len() > 1
                && a_try + 1 == ang_tries
            {
                rng.gen_range(0.0..std::f64::consts::TAU)
            } else {
                pp.candidate_angles[(rank + a_try) % pp.candidate_angles.len()]
            };
            let Some((lx, hx, ly, hy)) =
                valid_pivot_bounds(prep, spec_idx, theta, state.active_length)
            else {
                continue;
            };
            // Probe sparse points + full-height `3 x 7` grid across `[ly..hy]` (never skipping middle `y = 200..1300`)
            for s_try in 0..24 {
                let raw_pt = if !sparse_pts.is_empty() && s_try < 3 {
                    let sp = sparse_pts[(rank + s_try * 2) % sparse_pts.len()];
                    Vec2::new(
                        sp.x + rng.gen_range(-20.0..20.0),
                        sp.y + rng.gen_range(-20.0..20.0),
                    )
                } else {
                    let sub = s_try - 3; // 0..21 -> 3 x-cols * 7 y-rows across FULL `[ly, hy]`
                    let gx_f = ((sub % 3) as f64 - 1.0) * (half_w * 0.55);
                    let y_frac = (sub / 3) as f64 / 6.0;
                    let gy_f = ly + y_frac * (hy - ly) + rng.gen_range(-12.0..12.0);
                    Vec2::new(hot_center.x + gx_f + rng.gen_range(-18.0..18.0), gy_f)
                };
                let target = Vec2::new(raw_pt.x.clamp(lx, hx), raw_pt.y.clamp(ly, hy));
                let tf = RigidTransform::around_pivot(theta, pp.pivot, target);
                if let Some((raw, _)) = state.eval_piece_raw_bounded(prep, p_idx, tf, best_raw) {
                    best_raw = raw;
                    best_tf = tf;
                    if raw == 0.0 {
                        break;
                    }
                }
            }
            if best_raw == 0.0 {
                break;
            }
        }
        state.move_piece(prep, p_idx, best_tf);
        if state.piece_raw[p_idx] > 0.0 {
            coordinate_descent_piece(prep, state, p_idx, rng);
            if state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 26.0 {
                simplex_refine_piece(prep, state, p_idx);
            }
        }
    }

    state.recompute_all_losses(prep);
    if state.total_raw_loss > loss_before * 1.20 + 18.0 && !rng.gen_bool(0.12) {
        for (idx, &tf) in saved_tfs.iter().enumerate() {
            state.move_piece(prep, idx, tf);
        }
    }
}

/// Least-Loss Smart Set Insertion (`smart_insert_set`):
/// Places all pieces of `new_set_id` (largest area first!) into `base_insts` within `[0, active_length] x [0, W]`
/// with unplaced placeholders removed from `state.grid` so density sampling and collision checks see zero phantom pieces.
fn smart_insert_set_into_layout(
    prep: &PreparedProblem,
    mut base_insts: Vec<PlacedInstance>,
    new_set_id: usize,
    active_length: f64,
    rng: &mut StdRng,
    deadline: Instant,
) -> LayoutState {
    let sheet_w = prep.problem.width;
    let max_prev_x = base_insts
        .iter()
        .map(|x| x.aabb.max_x)
        .fold(0.0_f64, f64::max);

    let mut new_items: Vec<usize> = Vec::with_capacity(prep.pieces_per_set);
    for (spec_idx, sp) in prep.problem.pieces.iter().enumerate() {
        for _ in 0..sp.quantity {
            new_items.push(spec_idx);
        }
    }
    new_items.sort_by(|&a, &b| prep.pieces[b].area.partial_cmp(&prep.pieces[a].area).unwrap());

    // Reserve fixed capacity slots, then immediately remove unplaced placeholders from `state.grid`!
    let start_idx = base_insts.len();
    for &spec_idx in &new_items {
        let pp = &prep.pieces[spec_idx];
        let theta = pp.candidate_angles[0];
        let (_lx, hx, ly, hy) = valid_pivot_bounds(prep, spec_idx, theta, active_length)
            .unwrap_or((
                50.0,
                (active_length - 50.0).max(55.0),
                50.0,
                (prep.problem.width - 50.0).max(55.0),
            ));
        let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(hx, 0.5 * (ly + hy)));
        base_insts.push(build_instance(prep, spec_idx, new_set_id, tf));
    }

    let mut state = LayoutState::new(prep, base_insts, active_length);
    let total = state.instances.len();
    for idx in start_idx..total {
        state.grid.remove(idx);
    }
    state.recompute_all_losses(prep);

    let mut sparse = Vec::with_capacity(24);
    let mut cav_pts = Vec::with_capacity(32);
    let mut candidates_xy = Vec::with_capacity(96);

    for (offset, &spec_idx) in new_items.iter().enumerate() {
        let idx = start_idx + offset;
        if Instant::now() >= deadline {
            for rem in idx..total {
                let inst = &state.instances[rem];
                state.grid.upsert_precise(
                    rem,
                    inst.aabb,
                    &inst.edge_chunks[..(inst.num_chunks as usize)],
                    &inst.world_poly,
                );
            }
            state.recompute_all_losses(prep);
            return state;
        }
        let pp = &prep.pieces[spec_idx];
        state.grid.sample_sparsest_points(
            active_length,
            rng.gen_range(0..100_000) + idx * 19,
            14,
            &mut sparse,
        );
        state
            .grid
            .collect_cavity_targets(max_prev_x.min(active_length), 24, &mut cav_pts);
        candidates_xy.clear();

        // 1. Dense structured grid inside open right-tail rectangle `[max_prev_x, active_length] x [0, W]`
        //    (e.g. `395 x 1500 mm` on `set_000119`: 6 x 8 = 48 ordered corner-first targets!)
        if active_length - max_prev_x >= 45.0 {
            let box_x0 = (max_prev_x - 32.0).max(0.0);
            let box_span = (active_length - box_x0).max(10.0);
            for tx_i in 0..6 {
                let fx = box_x0 + box_span * ((tx_i as f64 + 0.25) / 6.0);
                for ty_i in 0..8 {
                    let fy = sheet_w * ((ty_i as f64 + 0.35) / 8.0);
                    candidates_xy.push(Vec2::new(fx, fy));
                }
            }
        } else {
            let tail_start = (max_prev_x * 0.88).min(active_length * 0.80);
            for tx_i in 0..4 {
                let fx = tail_start + (active_length - tail_start) * ((tx_i as f64 + 0.35) / 4.0);
                for ty_i in 0..5 {
                    let fy = sheet_w * ((ty_i as f64 + 0.45) / 5.0);
                    candidates_xy.push(Vec2::new(fx, fy));
                }
            }
        }

        // 2. Large interior cavity centers + sparse density samples
        candidates_xy.extend_from_slice(&cav_pts);
        candidates_xy.extend_from_slice(&sparse);

        let n_ang = pp.candidate_angles.len();
        let try_ang = n_ang.min(12);
        let mut best_tf = state.instances[idx].tf;
        let mut best_score = f64::INFINITY;
        let mut best_zero_spot: Option<(f64, Vec2, (f64, f64, f64, f64))> = None;

        'ang_loop: for ai in 0..try_ang {
            // Always test the 4 exact MBR orthogonal orientations (`0..4`) first without offset scrambling!
            let theta = if ai < 4 && n_ang >= 4 {
                pp.candidate_angles[ai]
            } else {
                pp.candidate_angles[(ai + offset) % n_ang]
            };
            let Some((lx, hx, ly, hy)) =
                valid_pivot_bounds(prep, spec_idx, theta, active_length)
            else {
                continue;
            };
            for &pt in &candidates_xy {
                let jitter = if pt.x >= max_prev_x - 36.0 { 4.5 } else { 10.0 };
                let target = Vec2::new(
                    (pt.x + rng.gen_range(-jitter..jitter)).clamp(lx, hx),
                    (pt.y + rng.gen_range(-jitter..jitter)).clamp(ly, hy),
                );
                let tf = RigidTransform::around_pivot(theta, pp.pivot, target);
                let x_tie = target.x * 1e-5 + target.y * 1e-7;
                let cutoff_raw = if best_score.is_finite() {
                    (best_score - x_tie).max(1e-9)
                } else {
                    f64::INFINITY
                };
                if let Some((raw, _)) = state.eval_piece_raw_bounded(prep, idx, tf, cutoff_raw) {
                    let score = raw + x_tie;
                    if score < best_score {
                        best_score = score;
                        best_tf = tf;
                        if raw == 0.0 {
                            best_zero_spot = Some((theta, target, (lx, hx, ly, hy)));
                            if target.x <= max_prev_x + 90.0 {
                                break 'ang_loop;
                            }
                        }
                    }
                }
            }
        }

        // Flush-settle any zero-loss placement into the corner of its cavity / tail box so subsequent
        // pieces of the set see maximum contiguous rectangular headroom!
        if let Some((z_th, z_pt, z_bounds)) = best_zero_spot {
            let settled = settle_zero_loss_in_cavity(prep, &mut state, idx, z_th, z_pt, z_bounds);
            if state
                .eval_piece_at_bounded(prep, idx, settled, 1e-12)
                .is_some()
            {
                best_tf = settled;
            }
        }

        state.move_piece(prep, idx, best_tf);
        if state.piece_raw[idx] > 0.0 {
            coordinate_descent_piece(prep, &mut state, idx, rng);
        }
    }

    state.recompute_all_losses(prep);
    state
}

fn init_smart_in_sheet(
    prep: &PreparedProblem,
    prev_layout: &[PlacedInstance],
    n_target: usize,
    rng: &mut StdRng,
    deadline: Instant,
) -> LayoutState {
    smart_insert_set_into_layout(
        prep,
        prev_layout.to_vec(),
        n_target,
        prep.problem.length,
        rng,
        deadline,
    )
}

/// Localized Right-Frontier & Large-Cavity Subproblem Worker (`WorkerKind::TailFrontier`):
/// Freezes the clean crystal bands on the left (`x < frontier_cut_x`) so Sparrow concentrates 100% of moves
/// on packing the newly added `n_target` set + rearranging the rightmost `650..1050 mm` frontier & interior holes!
fn run_tail_frontier_worker(
    prep: &PreparedProblem,
    prev_layout: &[PlacedInstance],
    n_target: usize,
    worker_id: usize,
    rng: &mut StdRng,
    shared: &LevelShared,
) {
    let sheet_l = prep.problem.length;
    let sheet_w = prep.problem.width;
    let mut restart_idx = 0usize;

    while !shared.should_stop() {
        let shortest = shared.shortest_prev.lock().unwrap().clone();
        let base: &[PlacedInstance] = shortest.as_deref().unwrap_or(prev_layout);
        let base_count = base.len();
        let base_max_x = used_length(base);
        let l_scale = (sheet_l / 6000.0).clamp(0.45, 2.50);
        let depth = match (worker_id + restart_idx) % 3 {
            0 => 720.0 * l_scale,
            1 => 980.0 * l_scale,
            _ => 1280.0 * l_scale,
        };
        let frontier_cut_x = (base_max_x - depth).max(sheet_l * 0.35);

        let mut state = init_smart_in_sheet(prep, base, n_target, rng, shared.hard_deadline);
        let n_pieces = state.instances.len();
        if n_pieces == 0 {
            return;
        }
        let mut movable: Vec<bool> = (0..n_pieces)
            .map(|i| {
                i >= base_count
                    || state.instances[i].aabb.max_x >= frontier_cut_x
                    || state.piece_raw[i] > 0.0
            })
            .collect();
        let mut active_indices: Vec<usize> = (0..n_pieces).filter(|&i| movable[i]).collect();

        let gls_period = active_indices.len().clamp(18, 84);
        let round_cap_steps = gls_period * 18;
        let mut steps_since_best = 0usize;
        let mut best_local_raw = f64::INFINITY;
        let mut cav_pts = Vec::with_capacity(32);
        let mut jump_pts = Vec::with_capacity(48);

        for iter in 0..round_cap_steps {
            if (iter & 31) == 0 && shared.should_stop() {
                break;
            }
            if state.total_raw_loss <= 1e-12 {
                state.recompute_all_losses(prep);
                if state.total_raw_loss <= 1e-12
                    && shared.try_publish_valid(prep, &state.instances, n_target)
                {
                    return;
                }
            }
            shared.report_loss(state.total_raw_loss);
            if state.total_raw_loss + 1e-5 < best_local_raw {
                best_local_raw = state.total_raw_loss;
                steps_since_best = 0;
            } else {
                steps_since_best += 1;
            }

            // Pick colliding piece from `active_indices`; unfreeze 1-hop grazed boundary pieces if needed
            let mut pick: Option<usize> = None;
            let mut best_w = 0.0_f64;
            for &idx in &active_indices {
                let w = state.piece_weighted[idx];
                if w > 0.0 {
                    let noisy = w * rng.gen_range(0.75..1.25);
                    if noisy > best_w {
                        best_w = noisy;
                        pick = Some(idx);
                    }
                }
            }
            if pick.is_none() {
                for i in 0..n_pieces {
                    let w = state.piece_weighted[i];
                    if w > 0.0 {
                        if !movable[i] && state.instances[i].aabb.max_x >= frontier_cut_x - 280.0 {
                            movable[i] = true;
                            active_indices.push(i);
                        }
                        if w > best_w {
                            best_w = w;
                            pick = Some(i);
                        }
                    }
                }
            }
            let Some(p_idx) = pick else {
                state.recompute_all_losses(prep);
                if state.total_raw_loss <= 1e-12
                    && shared.try_publish_valid(prep, &state.instances, n_target)
                {
                    return;
                }
                break;
            };

            // Build frontier-focused + interior-cavity jump targets (never sprays pieces onto frozen left bands!)
            jump_pts.clear();
            let tail_x0 = frontier_cut_x.max(0.0);
            for _ in 0..8 {
                jump_pts.push(Vec2::new(
                    rng.gen_range(tail_x0..sheet_l.max(tail_x0 + 10.0)),
                    rng.gen_range(20.0..(sheet_w - 20.0).max(25.0)),
                ));
            }
            if (iter & 7) == 0 || cav_pts.is_empty() {
                state
                    .grid
                    .collect_cavity_targets(sheet_l, 20, &mut cav_pts);
            }
            for &cp in cav_pts.iter().take(6) {
                jump_pts.push(cp);
            }

            try_global_jump(prep, &mut state, p_idx, &jump_pts, rng);
            if state.piece_raw[p_idx] > 0.0 {
                coordinate_descent_piece(prep, &mut state, p_idx, rng);
                if state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 28.0 {
                    simplex_refine_piece(prep, &mut state, p_idx);
                }
            }
            if steps_since_best > 0 && steps_since_best.is_multiple_of((gls_period / 2).max(10)) {
                if state.piece_raw[p_idx] > 0.0 && state.piece_raw[p_idx] <= 36.0 {
                    try_neighbor_push(prep, &mut state, p_idx, rng);
                }
            }
            if steps_since_best > 0 && steps_since_best.is_multiple_of(gls_period) {
                state.update_gls_weights(prep);
                try_swap_escape(prep, &mut state, p_idx, rng);
                if state.total_raw_loss > 0.0 {
                    try_coupled_pair_move(prep, &mut state, p_idx, rng);
                }
                if state.total_raw_loss > 0.0 {
                    try_crystal_row_and_tail_morph(prep, &mut state, p_idx, rng);
                }
            }
            if steps_since_best >= gls_period * 6 && best_local_raw > 18.0 {
                break;
            }
        }
        shared.flush_evals(&mut state);
        restart_idx += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn run_jostle_lns_worker(
    prep: &PreparedProblem,
    lattice_cells: &crate::solver::lattice::LatticeCellSets,
    prev_layout: &[PlacedInstance],
    n_target: usize,
    worker_id: usize,
    rng: &mut StdRng,
    shared: &LevelShared,
) {
    let sheet_l = prep.problem.length;
    let mut round = 0usize;

    while !shared.should_stop() {
        let mut cur_insts: Option<Vec<PlacedInstance>> = if !shared.lattice_seeds.is_empty() {
            let pick = (worker_id + round) % shared.lattice_seeds.len();
            Some(shared.lattice_seeds[pick].1.clone())
        } else {
            let sdl = (Instant::now() + Duration::from_millis(850)).min(shared.hard_deadline);
            crate::solver::strip_pack::solve_extended_jostle_seeds(
                prep,
                lattice_cells,
                n_target,
                sheet_l * 1.18,
                sdl,
            )
            .into_iter()
            .next()
            .map(|(_, insts)| insts)
        };

        let Some(mut insts) = cur_insts.take() else {
            // Fallback to normal StripShrink round when no extended seed fits within `1.18 * L`
            let mut st = init_strip_shrink_smart(
                prep,
                prev_layout,
                n_target,
                worker_id + round,
                rng,
                &shared.found_valid,
                shared.hard_deadline,
            );
            let until = (Instant::now() + Duration::from_millis(2400)).min(shared.hard_deadline);
            separate_loop(
                prep,
                lattice_cells,
                prev_layout,
                &mut st,
                n_target,
                worker_id,
                rng,
                shared,
                Some(until),
            );
            shared.flush_evals(&mut st);
            round += 1;
            continue;
        };

        let mut cur_len = used_length(&insts);
        if cur_len <= sheet_l && shared.try_publish_valid(prep, &insts, n_target) {
            return;
        }

        let mut lns_stall = 0usize;
        for lns_it in 0..28usize {
            if shared.should_stop() || lns_stall >= 12 {
                break;
            }
            let n_all = insts.len();
            if n_all < 4 {
                break;
            }

            let mut is_ruined = vec![false; n_all];

            let x_scan_lo = if lns_it % 2 == 0 {
                // Right-tail evacuation + interior-cavity Skyline harvest
                let win_w = rng.gen_range(400.0..860.0);
                let mut by_right: Vec<usize> = (0..n_all)
                    .filter(|&i| insts[i].aabb.max_x >= cur_len - win_w)
                    .collect();
                by_right.sort_by(|&a, &b| {
                    insts[b]
                        .aabb
                        .max_x
                        .partial_cmp(&insts[a].aabb.max_x)
                        .unwrap()
                });
                let cap = rng.gen_range(10..=28).min(by_right.len());
                for &idx in by_right.iter().take(cap) {
                    is_ruined[idx] = true;
                }
                0.0
            } else {
                // Interior seam slice + rightmost frontier stragglers
                let hi_lim = (cur_len - 240.0).max(280.0);
                let seam_x = rng.gen_range(240.0..=hi_lim);
                let half_w = rng.gen_range(220.0..340.0);
                let mut seam_cands: Vec<(f64, usize)> = (0..n_all)
                    .filter_map(|i| {
                        let cx = 0.5 * (insts[i].aabb.min_x + insts[i].aabb.max_x);
                        let dx = (cx - seam_x).abs();
                        if dx <= half_w {
                            Some((dx, i))
                        } else {
                            None
                        }
                    })
                    .collect();
                seam_cands.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                let cap_s = rng.gen_range(8..=20).min(seam_cands.len());
                for &(_, idx) in seam_cands.iter().take(cap_s) {
                    is_ruined[idx] = true;
                }
                let mut tail_cands: Vec<usize> = (0..n_all).filter(|&i| !is_ruined[i]).collect();
                tail_cands.sort_by(|&a, &b| {
                    insts[b]
                        .aabb
                        .max_x
                        .partial_cmp(&insts[a].aabb.max_x)
                        .unwrap()
                });
                for &idx in tail_cands.iter().take(rng.gen_range(3..=6)) {
                    is_ruined[idx] = true;
                }
                (seam_x - half_w - 80.0).max(0.0)
            };

            let mut fixed_obs = Vec::with_capacity(n_all);
            let mut ruined_items = Vec::new();
            for (i, inst) in insts.iter().enumerate() {
                if is_ruined[i] {
                    ruined_items.push((i, inst.spec_idx, inst.set_id));
                } else {
                    fixed_obs.push(inst.clone());
                }
            }
            if ruined_items.is_empty() {
                lns_stall += 1;
                continue;
            }

            let target_cap = (cur_len - 1.0).max(sheet_l);
            let iter_dl = (Instant::now() + Duration::from_millis(95)).min(shared.hard_deadline);
            if let Some(repacked) = crate::solver::strip_pack::recreate_window_skyline(
                prep,
                lattice_cells,
                &fixed_obs,
                &ruined_items,
                x_scan_lo,
                target_cap,
                STAGE2_SAFE_GAP,
                worker_id + round * 7 + lns_it,
                iter_dl,
            ) {
                let mut cand = insts.clone();
                for (st_idx, placed_inst) in repacked {
                    cand[st_idx] = placed_inst;
                }
                let new_len = used_length(&cand);
                if new_len + 0.1 < cur_len {
                    insts = cand;
                    cur_len = new_len;
                    lns_stall = 0;
                    shared.report_shrink_progress(cur_len, sheet_l);
                    if cur_len <= sheet_l && shared.try_publish_valid(prep, &insts, n_target) {
                        return;
                    }
                    continue;
                }
            }
            lns_stall += 1;
        }

        if shared.should_stop() {
            return;
        }

        // Smoothly StripShrink-polish the LNS-compacted layout down into `[0, sheet_l]`
        let start_active = if cur_len <= sheet_l * 1.07 {
            (cur_len - (cur_len * 0.005).clamp(8.0, 22.0)).max(sheet_l)
        } else {
            sheet_l
        };
        for inst in &mut insts {
            if inst.aabb.max_x > start_active - STAGE2_SHEET_MARGIN {
                let pp = &prep.pieces[inst.spec_idx];
                let piv = inst.tf.apply(pp.pivot);
                if let Some((lx, hx, ly, hy)) =
                    valid_pivot_bounds(prep, inst.spec_idx, inst.tf.theta, start_active)
                {
                    let clamped = Vec2::new(piv.x.clamp(lx, hx), piv.y.clamp(ly, hy));
                    *inst = build_instance(
                        prep,
                        inst.spec_idx,
                        inst.set_id,
                        RigidTransform::around_pivot(inst.tf.theta, pp.pivot, clamped),
                    );
                }
            }
        }
        let mut state = LayoutState::new(prep, insts, start_active);
        let polish_until = (Instant::now() + Duration::from_millis(3600)).min(shared.hard_deadline);
        separate_loop(
            prep,
            lattice_cells,
            prev_layout,
            &mut state,
            n_target,
            worker_id,
            rng,
            shared,
            Some(polish_until),
        );
        if !shared.should_stop()
            && (state.active_length <= sheet_l * 1.018 || state.total_raw_loss <= 28.0)
        {
            let ext_until = (Instant::now() + Duration::from_millis(3800)).min(shared.hard_deadline);
            separate_loop(
                prep,
                lattice_cells,
                prev_layout,
                &mut state,
                n_target,
                worker_id,
                rng,
                shared,
                Some(ext_until),
            );
        }
        shared.flush_evals(&mut state);
        round += 1;
    }
}

fn init_strip_shrink_smart(
    prep: &PreparedProblem,
    prev_layout: &[PlacedInstance],
    n_target: usize,
    variant: usize,
    rng: &mut StdRng,
    abort_flag: &AtomicBool,
    deadline: Instant,
) -> LayoutState {
    let sheet_l = prep.problem.length;
    let prev_n = (prev_layout.len() / prep.pieces_per_set.max(1)).max(1);

    // True Extended-Strip Sparrow warm-start:
    // 1) Half of StripShrink workers pack `n_target` sets cleanly (`0.0` overlap, including 1500 mm column-mix
    //    and balanced wave-knapsack!) on `[0, ext_c_len]` up to 960 pieces!
    if variant.is_multiple_of(2)
        && n_target * prep.pieces_per_set <= 960
        && !abort_flag.load(Ordering::Relaxed)
        && Instant::now() + Duration::from_millis(950) < deadline
    {
        let ratio_ext =
            (((n_target as f64) / (prev_n as f64)) * 1.050 + (variant % 4) as f64 * 0.015)
                .clamp(1.03, 1.24);
        let ext_c_len = sheet_l * ratio_ext;
        let seed_deadline = (Instant::now() + Duration::from_millis(900)).min(deadline);
        let strat_pick = match (variant / 2) % 6 {
            0 => 8,
            1 => 6,
            2 => 9,
            3 => 7,
            4 => 0,
            _ => 1,
        };
        if let Some(mut ext_insts) = crate::solver::constructive::solve_extended_constructive_seed(
            prep,
            n_target,
            ext_c_len,
            strat_pick,
            abort_flag,
            seed_deadline,
        ) {
            let max_x = used_length(&ext_insts);
            if max_x <= sheet_l {
                return LayoutState::new(prep, ext_insts, sheet_l);
            }
            let start_active = (max_x - (max_x * 0.005).clamp(10.0, 26.0)).max(sheet_l);
            for inst in &mut ext_insts {
                if inst.aabb.max_x > start_active - STAGE2_SHEET_MARGIN {
                    let pp = &prep.pieces[inst.spec_idx];
                    let piv = current_world_pivot(prep, inst);
                    if let Some((lx, hx, ly, hy)) =
                        valid_pivot_bounds(prep, inst.spec_idx, inst.tf.theta, start_active)
                    {
                        let tf = RigidTransform::around_pivot(
                            inst.tf.theta,
                            pp.pivot,
                            Vec2::new(piv.x.clamp(lx, hx), piv.y.clamp(ly, hy)),
                        );
                        *inst = build_instance(prep, inst.spec_idx, inst.set_id, tf);
                    }
                }
            }
            return LayoutState::new(prep, ext_insts, start_active);
        }
    }

    // 2) Keep `prev_layout` 100% uncrushed (`0.0` interior overlap!) and append `n_target` into an open
    //    extended right tail (`ext_len > 6000 mm`) so `StripShrink` compresses a clean valid wave!
    let prev_max_x = used_length(prev_layout).max(sheet_l * 0.85);
    let set_pitch = sheet_l / (n_target as f64).max(2.0);
    let tail_mult = 0.92 + ((variant % 4) as f64) * 0.14;
    let ext_len = (prev_max_x + set_pitch * tail_mult).clamp(sheet_l * 1.012, sheet_l * 1.20);
    smart_insert_set_into_layout(prep, prev_layout.to_vec(), n_target, ext_len, rng, deadline)
}

#[allow(clippy::too_many_arguments)]
fn init_lattice_seed(
    prep: &PreparedProblem,
    _lattice_cells: &crate::solver::lattice::LatticeCellSets,
    level_lattice_seeds: &[(f64, Vec<PlacedInstance>)],
    prev_layout: &[PlacedInstance],
    n_target: usize,
    variant: usize,
    rng: &mut StdRng,
    abort_flag: &AtomicBool,
    deadline: Instant,
) -> LayoutState {
    let sheet_l = prep.problem.length;
    if !abort_flag.load(Ordering::Relaxed) && !level_lattice_seeds.is_empty() {
        let pick_idx = if level_lattice_seeds.len() >= 2
            && level_lattice_seeds[1].0 <= level_lattice_seeds[0].0 + 85.0
        {
            variant % level_lattice_seeds.len().min(4)
        } else {
            variant % level_lattice_seeds.len().min(2)
        };
        let (max_x, base_insts) = &level_lattice_seeds[pick_idx];
        let max_x = *max_x;
        let mut ext_insts = base_insts.clone();
        if max_x <= sheet_l {
            return LayoutState::new(prep, ext_insts, sheet_l);
        }
        if max_x <= sheet_l * 1.18 {
            let start_active = (max_x - (max_x * 0.005).clamp(10.0, 26.0)).max(sheet_l);
            for inst in &mut ext_insts {
                if inst.aabb.max_x > start_active - STAGE2_SHEET_MARGIN {
                    let pp = &prep.pieces[inst.spec_idx];
                    let piv = current_world_pivot(prep, inst);
                    if let Some((lx, hx, ly, hy)) =
                        valid_pivot_bounds(prep, inst.spec_idx, inst.tf.theta, start_active)
                    {
                        let jitter_y = rng.gen_range(-8.0..8.0);
                        let tf = RigidTransform::around_pivot(
                            inst.tf.theta,
                            pp.pivot,
                            Vec2::new(piv.x.clamp(lx, hx), (piv.y + jitter_y).clamp(ly, hy)),
                        );
                        *inst = build_instance(prep, inst.spec_idx, inst.set_id, tf);
                    }
                }
            }
            return LayoutState::new(prep, ext_insts, start_active);
        }
    }
    init_strip_shrink_smart(
        prep,
        prev_layout,
        n_target,
        variant,
        rng,
        abort_flag,
        deadline,
    )
}

fn init_from_scratch(
    prep: &PreparedProblem,
    n_target: usize,
    rng: &mut StdRng,
) -> Vec<PlacedInstance> {
    let sheet_l = prep.problem.length;
    let sheet_w = prep.problem.width;
    let total = n_target * prep.pieces_per_set;
    let mut items: Vec<(usize, usize)> = Vec::with_capacity(total);
    for sid in 1..=n_target {
        for (spec_idx, sp) in prep.problem.pieces.iter().enumerate() {
            for _ in 0..sp.quantity {
                items.push((spec_idx, sid));
            }
        }
    }
    items.sort_by(|a, b| prep.pieces[b.0].area.partial_cmp(&prep.pieces[a.0].area).unwrap());

    let cols = ((total as f64 * (sheet_l / sheet_w)).sqrt().ceil() as usize).max(1);
    let rows = total.div_ceil(cols).max(1);
    let dx = sheet_l / (cols as f64);
    let dy = sheet_w / (rows as f64);

    let mut insts = Vec::with_capacity(total);
    for (idx, (spec_idx, sid)) in items.into_iter().enumerate() {
        let pp = &prep.pieces[spec_idx];
        let cx = idx / rows;
        let cy = idx % rows;
        let theta = if matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous)
            && pp.candidate_angles.len() > 1
            && rng.gen_bool(0.35)
        {
            rng.gen_range(0.0..std::f64::consts::TAU)
        } else {
            pp.candidate_angles[rng.gen_range(0..pp.candidate_angles.len())]
        };
        let (lx, hx, ly, hy) =
            valid_pivot_bounds(prep, spec_idx, theta, sheet_l).unwrap_or((30.0, sheet_l - 30.0, 30.0, sheet_w - 30.0));
        let x = ((cx as f64 + 0.5) * dx + rng.gen_range(-dx * 0.25..dx * 0.25)).clamp(lx, hx);
        let y = ((cy as f64 + 0.5) * dy + rng.gen_range(-dy * 0.25..dy * 0.25)).clamp(ly, hy);
        let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(x, y));
        insts.push(build_instance(prep, spec_idx, sid, tf));
    }
    insts
}

fn build_periodic_block_sparrow_seed(
    prep: &PreparedProblem,
    n_target: usize,
    worker_id: usize,
    rng: &mut StdRng,
    shared: &LevelShared,
) -> Option<Vec<PlacedInstance>> {
    // On low-`n` high-type sets (`n_target <= 10`), prefer `k = 2` so every `q = 1` piece forms a 180-deg self-pair!
    let k = if n_target <= 10 && n_target >= 4 {
        if worker_id.is_multiple_of(3) && !n_target.is_multiple_of(2) {
            1usize
        } else {
            2usize
        }
    } else if worker_id.is_multiple_of(2) && n_target >= 6 {
        2usize
    } else {
        1usize.max((n_target / 8).clamp(1, 3))
    };
    let sheet_l = prep.problem.length;
    let sheet_w = prep.problem.width;
    let target_pitch = (sheet_l * (k as f64)) / (n_target as f64);

    // Seed from Stage 1A's compact block packer when feasible so compression starts from zero loss
    let seed_cap = (Instant::now() + Duration::from_millis(120)).min(shared.hard_deadline);
    let (block_insts, start_block_l) = if let Some(seeded) =
        crate::solver::tiling::pack_compact_block_seed(prep, k, worker_id, seed_cap)
    {
        let mx = seeded
            .iter()
            .map(|x| x.aabb.max_x)
            .fold(target_pitch, f64::max)
            .min(sheet_l);
        (seeded, (mx + 2.0).min(sheet_l))
    } else {
        let init_block_l = (target_pitch * 1.35).min(sheet_l);
        let block_total = k * prep.pieces_per_set;
        let mut insts = Vec::with_capacity(block_total);
        for sid in 1..=k {
            for (spec_idx, sp) in prep.problem.pieces.iter().enumerate() {
                let pp = &prep.pieces[spec_idx];
                for _ in 0..sp.quantity {
                    let theta = pp.candidate_angles[rng.gen_range(0..pp.candidate_angles.len())];
                    let (lx, hx, ly, hy) = valid_pivot_bounds(prep, spec_idx, theta, init_block_l)
                        .unwrap_or((25.0, (init_block_l - 25.0).max(26.0), 25.0, sheet_w - 25.0));
                    let x = rng.gen_range(lx..hx.max(lx + 0.1));
                    let y = rng.gen_range(ly..hy.max(ly + 0.1));
                    let tf = RigidTransform::around_pivot(theta, pp.pivot, Vec2::new(x, y));
                    insts.push(build_instance(prep, spec_idx, sid, tf));
                }
            }
        }
        (insts, init_block_l)
    };

    let mut b_state = LayoutState::new(prep, block_insts, start_block_l);
    let sub_budget = if n_target <= 10 {
        Duration::from_millis(2400)
    } else {
        Duration::from_millis(1500)
    };
    let t0 = Instant::now();
    let mut sparse = Vec::with_capacity(12);
    let mut best_valid_block: Option<Vec<PlacedInstance>> = None;
    let mut b_iter = 0usize;
    let gls_step = b_state.instances.len().clamp(24, 96);

    while t0.elapsed() < sub_budget && !shared.should_stop() {
        b_iter += 1;
        if b_state.total_raw_loss <= 1e-12 {
            b_state.recompute_all_losses(prep);
            if b_state.total_raw_loss <= 1e-12 {
                best_valid_block = Some(b_state.instances.clone());
                let max_x = b_state
                    .instances
                    .iter()
                    .map(|x| x.aabb.max_x)
                    .fold(10.0, f64::max);
                let next_l = max_x * 0.965;
                if next_l < target_pitch * 0.86 {
                    break;
                }
                b_state.set_active_length(prep, next_l);
                continue;
            }
        }
        if let Some(p_idx) = pick_colliding_piece(&b_state, rng) {
            b_state.grid.sample_sparsest_points(
                b_state.active_length,
                b_iter.wrapping_mul(17) + p_idx,
                8,
                &mut sparse,
            );
            try_global_jump(prep, &mut b_state, p_idx, &sparse, rng);
            if b_state.piece_raw[p_idx] > 0.0 {
                coordinate_descent_piece(prep, &mut b_state, p_idx, rng);
            }
            if b_iter.is_multiple_of(gls_step) {
                b_state.update_gls_weights(prep);
            }
        } else {
            break;
        }
    }
    shared.flush_evals(&mut b_state);

    let block = best_valid_block?;
    let min_x = block
        .iter()
        .map(|x| x.aabb.min_x)
        .fold(f64::INFINITY, f64::min);
    let max_x = block
        .iter()
        .map(|x| x.aabb.max_x)
        .fold(f64::NEG_INFINITY, f64::max);
    let span = (max_x - min_x).max(1.0);
    let shift0 = -min_x + 1e-3;
    let norm_block: Vec<PlacedInstance> = block
        .iter()
        .map(|inst| translate_instance(inst, inst.set_id, Vec2::new(shift0, 0.0)))
        .collect();

    let mut lo = ((k as f64) * prep.problem.set_area() / sheet_w.max(1.0) * 0.92).max(1.0);
    let mut hi = span + STAGE2_SAFE_GAP + 0.1;
    if lo > hi {
        lo = hi * 0.5;
    }
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        let max_mult = ((span / mid.max(1.0)).ceil() as usize).clamp(1, 8);
        let mut clash = false;
        'chk: for m in 1..=max_mult {
            let s = mid * (m as f64);
            for b in &norm_block {
                let shifted_aabb = Aabb {
                    min_x: b.aabb.min_x + s,
                    min_y: b.aabb.min_y,
                    max_x: b.aabb.max_x + s,
                    max_y: b.aabb.max_y,
                };
                let mut sb_opt: Option<PlacedInstance> = None;
                for a in &norm_block {
                    if !a.aabb.expanded(STAGE2_SAFE_GAP).intersects(shifted_aabb) {
                        continue;
                    }
                    let sb = sb_opt
                        .get_or_insert_with(|| translate_instance(b, b.set_id, Vec2::new(s, 0.0)));
                    if instances_violate_gap(a, sb, prep, STAGE2_SAFE_GAP) {
                        clash = true;
                        break 'chk;
                    }
                }
            }
        }
        if clash {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let pitch = hi + 1e-3;

    let max_copies = n_target / k;
    let mut out = Vec::with_capacity(n_target * prep.pieces_per_set);
    let mut placed_sets = 0usize;
    for c in 0..max_copies {
        let sx = (c as f64) * pitch;
        if span + sx > sheet_l - 1e-3 {
            break;
        }
        for inst in &norm_block {
            out.push(translate_instance(
                inst,
                placed_sets + inst.set_id,
                Vec2::new(sx, 0.0),
            ));
        }
        placed_sets += k;
    }

    if placed_sets == 0 {
        return None;
    }

    // Smartly insert remaining sets one by one!
    let mut st = LayoutState::new(prep, out, sheet_l);
    for sid in (placed_sets + 1)..=n_target {
        if shared.should_stop() {
            break;
        }
        st = smart_insert_set_into_layout(
            prep,
            st.instances,
            sid,
            sheet_l,
            rng,
            shared.hard_deadline,
        );
    }
    Some(st.instances)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::io::read_problem_str;
    use crate::solver::loss::sheet_boundary_loss;

    #[test]
    fn valid_pivot_bounds_guarantee_zero_boundary_loss_for_large_rotated_pieces() {
        let prob = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "BIG", "quantity": 1, "vertices": [[0,0],[484,0],[484,352],[0,352]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob);
        for deg in [0.0_f64, 17.0, 37.0, 90.0, 143.0, 271.0] {
            let theta = deg.to_radians();
            let (lx, hx, ly, hy) =
                valid_pivot_bounds(&prep, 0, theta, 6000.0).expect("must fit");
            for &(x, y) in &[(lx, ly), (hx, hy), (lx, hy), (hx, ly)] {
                let tf = RigidTransform::around_pivot(theta, prep.pieces[0].pivot, Vec2::new(x, y));
                let inst = build_instance(&prep, 0, 1, tf);
                assert_eq!(sheet_boundary_loss(&inst, &prep, 6000.0), 0.0);
            }
        }
    }

    #[test]
    fn compress_worker_only_publishes_shorter_verified_layouts() {
        let train_file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("train")
            .join("set_000000.json");
        if !train_file.exists() {
            return;
        }
        let prob = crate::io::read_problem(&train_file).unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let deadline = Instant::now() + Duration::from_secs(2);
        let tiled = crate::solver::constructive::solve_global_constructive(&prep, 0, deadline)
            .unwrap_or_default();
        // Keep up to the first 10 complete sets as a valid, not-yet-tight base layout.
        let mut ids: Vec<usize> = tiled.iter().map(|i| i.set_id).collect();
        ids.sort_unstable();
        ids.dedup();
        ids.truncate(10);
        let base_n = ids.len();
        if base_n < 2 {
            return;
        }
        let base: Vec<PlacedInstance> =
            tiled.into_iter().filter(|i| ids.binary_search(&i.set_id).is_ok()).collect();
        let base_len = used_length(&base);

        let now = Instant::now();
        let shared = LevelShared::new(now, now + Duration::from_secs(3), prep.pieces_per_set, base_n + 1, 0.0);
        let mut rng = StdRng::seed_from_u64(7);
        run_compress_worker(&prep, &crate::solver::lattice::LatticeCellSets::default(), &base, base_n, &mut rng, &shared);

        let short = shared.shortest_prev.lock().unwrap().clone();
        if let Some(short) = short {
            let rep = verify_solution(&prob, &instances_to_solution(&prep, &short));
            assert!(rep.valid && rep.n == base_n, "errors: {:?}", rep.errors);
            eprintln!("compress test: {base_n} sets, length {base_len:.1} -> {:.1}", used_length(&short));
            assert!(used_length(&short) < base_len);
        }
    }

    #[test]
    fn separates_odd_angle_and_deep_u_cavity_to_zero_loss() {
        let prob = read_problem_str(
            r#"{"L": 600, "W": 400, "pieces": [
              {"id": "U_FRAME", "quantity": 1, "vertices": [[0,0],[360,0],[360,360],[300,360],[300,60],[60,60],[60,360],[0,360]]},
              {"id": "INSERT", "quantity": 1, "vertices": [[0,0],[220,0],[220,270],[0,270]]},
              {"id": "TILTED", "quantity": 1, "vertices": [[0,42.3],[211.5,0],[228.4,84.5],[16.9,126.8]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let sol = separate_single_thread_for_test(&prep, 1, 2026, Duration::from_secs(6))
            .expect("Sparrow separation should pack U_FRAME + INSERT inside cavity + TILTED rotated");
        let rep = verify_solution(&prob, &sol);
        assert!(rep.valid && rep.n == 1, "errors: {:?}", rep.errors);
    }

    #[test]
    fn achieves_over_90_percent_utilization_on_interlocking_l_and_rect_sets() {
        // Stepped L-shapes (290 x 148, arm 73 -> A/MBR = 74.8% single-box ceiling,
        // 180-deg pair forms an exact 436 x 148 solid block at > 98% pair fill -> > 93% sheet utilization!).
        let prob = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "L_STEP", "quantity": 2, "vertices": [[0,0],[290,0],[290,73],[144,73],[144,148],[0,148]]},
              {"id": "RECT_FILL", "quantity": 1, "vertices": [[0,0],[146,0],[146,148],[0,148]]}
            ]}"#,
        )
        .unwrap();
        let outcome = crate::solver::solve_problem(
            &prob,
            &crate::solver::SolveConfig {
                time_limit_secs: 6.0,
                seed: 42,
                early_stop: false,
                target_sets: None,
            },
        );
        let rep = verify_solution(&prob, &outcome.solution);
        assert!(rep.valid, "invalid solution: {:?}", rep.errors);
        assert!(
            rep.utilization >= 0.90,
            "expected >= 90% utilization on interlocking L-set, got {:.2}% (n={})",
            rep.utilization * 100.0,
            rep.n
        );
    }

    #[test]
    fn tail_evacuation_teleports_rightmost_filler_across_wall_into_left_cavity() {
        // Wall spans full W = 1500 mm at x = 900..1020 (blocking pure -x slide),
        // leaving a deep vertical cavity at x = 220..880, y = 20..700 while a horizontal strip
        // sits stranded at x = 1400..1760 (360 x 70) and must teleport across the wall!
        let prob = read_problem_str(
            r#"{"L": 6000, "W": 1500, "pieces": [
              {"id": "LEFT_CAP", "quantity": 1, "vertices": [[0,0],[200,0],[200,1490],[0,1490]]},
              {"id": "WALL", "quantity": 1, "vertices": [[0,0],[120,0],[120,1490],[0,1490]]},
              {"id": "TOP_FILL", "quantity": 1, "vertices": [[0,0],[660,0],[660,720],[0,720]]},
              {"id": "STRIP", "quantity": 8, "vertices": [[0,0],[360,0],[360,65],[0,65]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let mut insts = vec![
            build_instance(&prep, 0, 1, RigidTransform::new(0.0, 2.0, 2.0)),
            build_instance(&prep, 1, 1, RigidTransform::new(0.0, 900.0, 2.0)),
            build_instance(&prep, 2, 1, RigidTransform::new(0.0, 215.0, 760.0)),
        ];
        for k in 0..8 {
            insts.push(build_instance(
                &prep,
                3,
                1,
                RigidTransform::new(0.0, 1150.0 + (k / 4) as f64 * 390.0, 60.0 + (k % 4) as f64 * 120.0),
            ));
        }
        let before_len = used_length(&insts);
        assert!(before_len > 1850.0);
        let compacted =
            compact_valid_layout_left(&prep, &insts, Instant::now() + Duration::from_secs(1));
        let after_len = used_length(&compacted);
        let rep = verify_solution(&prob, &instances_to_solution(&prep, &compacted));
        assert!(rep.valid && rep.n == 1, "errors: {:?}", rep.errors);
        assert!(
            after_len < 1150.0,
            "expected all 8 stranded strips to evacuate across wall into left cavity (< 1150 mm), got {after_len:.1}"
        );
    }

    #[test]
    fn elastic_cavity_compress_expands_tight_pocket_for_extra_piece() {
        // Two movable inner blocks at y = 10..260 and y = 370..620 leave only a 110 mm gap (too tight for
        // a 130 mm tall block stranded at x = 1400), while outer slack exists above y = 620 up to W = 800!
        let prob = read_problem_str(
            r#"{"L": 3000, "W": 800, "pieces": [
              {"id": "LEFT_WALL", "quantity": 1, "vertices": [[0,0],[120,0],[120,790],[0,790]]},
              {"id": "RIGHT_WALL", "quantity": 1, "vertices": [[0,0],[120,0],[120,790],[0,790]]},
              {"id": "JAW", "quantity": 2, "vertices": [[0,0],[320,0],[320,240],[0,240]]},
              {"id": "PLUG", "quantity": 4, "vertices": [[0,0],[260,0],[260,130],[0,130]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let insts = vec![
            build_instance(&prep, 0, 1, RigidTransform::new(0.0, 2.0, 2.0)),
            build_instance(&prep, 1, 1, RigidTransform::new(0.0, 520.0, 2.0)),
            build_instance(&prep, 2, 1, RigidTransform::new(0.0, 140.0, 10.0)),
            build_instance(&prep, 2, 1, RigidTransform::new(0.0, 140.0, 360.0)),
            build_instance(&prep, 3, 1, RigidTransform::new(0.0, 680.0, 40.0)),
            build_instance(&prep, 3, 1, RigidTransform::new(0.0, 680.0, 200.0)),
            build_instance(&prep, 3, 1, RigidTransform::new(0.0, 680.0, 360.0)),
            build_instance(&prep, 3, 1, RigidTransform::new(0.0, 1100.0, 40.0)),
        ];
        assert!(verify_solution(&prob, &instances_to_solution(&prep, &insts)).valid);
        let before_len = used_length(&insts);
        let now = Instant::now();
        let shared = LevelShared::new(now, now + Duration::from_millis(1200), 8, 2, 0.0);
        let mut rng = StdRng::seed_from_u64(42);
        run_compress_worker(&prep, &crate::solver::lattice::LatticeCellSets::default(), &insts, 1, &mut rng, &shared);

        let short = shared
            .shortest_prev
            .lock()
            .unwrap()
            .clone()
            .expect("elastic cavity expansion should compress layout");
        let rep = verify_solution(&prob, &instances_to_solution(&prep, &short));
        assert!(rep.valid && rep.n == 1, "errors: {:?}", rep.errors);
        assert!(
            used_length(&short) < before_len - 250.0,
            "expected rightmost PLUG evacuated into expanded jaw cavity, before={before_len:.1}, after={:.1}",
            used_length(&short)
        );
    }

    #[test]
    fn repair_near_valid_layout_fixes_minor_gap_touch_instead_of_rejecting() {
        let prob = read_problem_str(
            r#"{"L": 1000, "W": 500, "pieces": [
              {"id": "A", "quantity": 2, "vertices": [[0,0],[200,0],[200,150],[0,150]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob.clone());
        // Place two pieces with only 0.4 mm gap (< 1.0 mm required): verifier rejects, repair must fix!
        let insts = vec![
            build_instance(&prep, 0, 1, RigidTransform::new(0.0, 5.0, 5.0)),
            build_instance(&prep, 0, 1, RigidTransform::new(0.0, 205.4, 5.0)),
        ];
        assert!(!verify_solution(&prob, &instances_to_solution(&prep, &insts)).valid);
        let (repaired, sol) = repair_near_valid_layout(
            &prep,
            &insts,
            1,
            Duration::from_millis(300),
            Instant::now() + Duration::from_secs(2),
        )
        .expect("repair_near_valid_layout must repair minor 0.4 mm gap touch");
        assert_eq!(repaired.len(), 2);
        let rep = verify_solution(&prob, &sol);
        assert!(rep.valid && rep.n == 1, "errors: {:?}", rep.errors);
    }

    #[test]
    fn windowed_skyline_recreate_resolves_interior_jam_without_exploding_loss() {
        let prob = read_problem_str(
            r#"{"L": 2000, "W": 600, "pieces": [
              {"id": "P1", "quantity": 2, "vertices": [[0,0],[320,0],[320,180],[0,180]]},
              {"id": "P2", "quantity": 2, "vertices": [[0,0],[280,0],[280,160],[0,160]]}
            ]}"#,
        )
        .unwrap();
        let prep = PreparedProblem::new(prob);
        // Overlapping jam around `x = 300` inside a 2000 x 600 sheet with plenty of open room
        let insts = vec![
            build_instance(&prep, 0, 1, RigidTransform::new(0.0, 20.0, 20.0)),
            build_instance(&prep, 0, 1, RigidTransform::new(0.0, 180.0, 40.0)),
            build_instance(&prep, 1, 1, RigidTransform::new(0.0, 200.0, 50.0)),
            build_instance(&prep, 1, 1, RigidTransform::new(0.0, 220.0, 80.0)),
        ];
        let mut state = LayoutState::new(&prep, insts, 2000.0);
        let init_loss = state.total_raw_loss;
        assert!(init_loss > 50.0);
        let now = Instant::now();
        let shared = LevelShared::new(now, now + Duration::from_secs(2), 4, 1, 0.5);
        let mut rng = StdRng::seed_from_u64(7);
        let mut sparse = Vec::new();
        ruin_and_recreate_hotspot(&prep, &crate::solver::lattice::LatticeCellSets::default(), &mut state, &mut sparse, &mut rng, &shared);
        state.recompute_all_losses(&prep);
        assert!(
            state.total_raw_loss < init_loss,
            "expected windowed skyline recreate to drop jam loss ({init_loss:.1} -> {:.1})",
            state.total_raw_loss
        );
    }

    /// V11.2 superset regression: on `set_000768` V9 reaches `n = 15` through a V9 jostle seed that overhangs
    /// `L` by only ~20 mm (then repaired); V10's rewritten strip-pack never produces it. Stage 2 therefore runs
    /// the verbatim V9 strip-pack first, and it must keep producing a repairable (`<= L + 58 mm`) seed.
    #[test]
    fn v9_jostle_seeds_keep_repairable_seed_on_set_000768() {
        let train_file = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .join("train")
            .join("set_000768.json");
        if !train_file.exists() {
            return;
        }
        let prob = crate::io::read_problem(&train_file).unwrap();
        let prep = PreparedProblem::new(prob.clone());
        let pool = rayon::ThreadPoolBuilder::new().num_threads(4).build().unwrap();
        let best = pool.install(|| {
            let cells = crate::solver::lattice::compute_all_lattice_cells(
                &prep,
                Instant::now() + Duration::from_secs(20),
            );
            let seeds = crate::solver::strip_pack_v9::solve_extended_jostle_seeds(
                &prep,
                &cells.classic,
                15,
                prep.problem.length * 1.16,
                Instant::now() + Duration::from_secs(12),
            );
            seeds.iter().map(|s| s.0).fold(f64::INFINITY, f64::min)
        });
        eprintln!("set_000768 n=15 best V9 jostle seed: {best:.1} mm");
        assert!(best <= prep.problem.length + 58.0, "best V9 jostle seed {best:.1} mm is not repairable");
    }
}
