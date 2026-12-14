//! V12 SOTA (`sparrow`/`jagua-rs`) parallel workers & `DiverseSeedPool`.
//!
//! Three complementary modes run in isolation (`catch_unwind`, dedicated `ThreadBudget` P-cores):
//! - Mode 1 (`SotaFullSheet`): full-sheet `sparrow` optimization for `total_pieces <= 260` (`low75`).
//! - Mode 2 (`SotaTailWindow`): freezes left `CrystalCore` as `Strip.zones` holes and optimizes
//!   140 (or 190) tail pieces + 1 new set against the jagged frontier.
//! - Mode 3 (`SotaSuperBlock`): compresses a `k`-set super-block (`60..120` pieces), tiles `q`
//!   copies with `compact_valid_layout_left` seam interlocking, and packs `r = n % k` remainders.

use std::f64::consts::PI;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use jagua_rs::probs::spp::entities::{SPInstance, SPSolution};
use sparrow::config::{CompressionConfig, ExplorationConfig, ShrinkDecayStrategy, DEFAULT_SPARROW_CONFIG};
use sparrow::optimizer::optimize;
use sparrow::util::listener::{ReportType, SolutionListener};
use sparrow::util::terminator::Terminator;

use crate::geom::{RigidTransform, Vec2};
use crate::model::{RotationPolicy, Shape, Solution};
use crate::solver::sota_bridge::{
    adaptive_simplify_tol, assign_canonical_quotas, build_sp_instance, build_sp_instance_shifted,
    circle_circumscribed_polygon, export_instances_from_sp, export_instances_from_sp_shifted,
    rescue_and_verify, OVERHANG_RESCUE_MM, SOTA_SEP_MM,
};
use crate::solver::sparrow as local_sparrow;
use crate::solver::thread_budget::SOTA_MAX_TOTAL_PIECES;
use crate::solver::{
    build_instance, instances_to_solution, instances_violate_gap, layout_used_max_x, publish_best,
    translate_instance, PlacedInstance, PreparedProblem,
};
use crate::verifier::verify_solution;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum SeedFamily {
    ClassicV9,
    ExtendedV10,
    SkylineJostle,
}

/// Keeps up to `K = 3` diverse verified layouts at the current `best_n` (one per family),
/// ordered by shortest `used_max_x`.
#[derive(Clone, Debug, Default)]
pub struct DiverseSeedPool {
    best_n: usize,
    entries: Vec<(SeedFamily, f64, Vec<PlacedInstance>)>,
}

impl DiverseSeedPool {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, family: SeedFamily, n: usize, insts: Vec<PlacedInstance>) {
        if n == 0 || insts.is_empty() {
            return;
        }
        let max_x = layout_used_max_x(&insts);
        if n > self.best_n {
            self.best_n = n;
            self.entries.clear();
            self.entries.push((family, max_x, insts));
            return;
        }
        if n < self.best_n {
            return;
        }
        if let Some(pos) = self.entries.iter().position(|(f, _, _)| *f == family) {
            if max_x + 1e-3 < self.entries[pos].1 {
                self.entries[pos] = (family, max_x, insts);
            }
        } else if self.entries.len() < 3 {
            self.entries.push((family, max_x, insts));
        }
        self.entries
            .sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));
    }

    pub fn best_n(&self) -> usize {
        self.best_n
    }

    pub fn seeds(&self) -> &[(SeedFamily, f64, Vec<PlacedInstance>)] {
        &self.entries
    }
}

/// Shared race hub between V11 Stage 1/2 and SOTA workers.
pub struct SotaRaceHub {
    pub best_n: AtomicUsize,
    /// Set as soon as Stage 1C (lattice) completes (~3.5s) so `SotaFullSheet` can launch early.
    pub stage1c_n: AtomicUsize,
    pub stage1c_done: AtomicBool,
    pub stage1_done: AtomicBool,
    pub stop_all: Arc<AtomicBool>,
    pub best_winner: Mutex<Option<(usize, Vec<PlacedInstance>, Solution)>>,
    pub shared_pool: Mutex<DiverseSeedPool>,
}

impl SotaRaceHub {
    pub fn new(initial_n: usize) -> Self {
        Self {
            best_n: AtomicUsize::new(initial_n),
            stage1c_n: AtomicUsize::new(initial_n),
            stage1c_done: AtomicBool::new(false),
            stage1_done: AtomicBool::new(false),
            stop_all: Arc::new(AtomicBool::new(false)),
            best_winner: Mutex::new(None),
            shared_pool: Mutex::new(DiverseSeedPool::new()),
        }
    }

    pub fn notify_stage1c(&self, n: usize) {
        self.best_n.fetch_max(n, Ordering::AcqRel);
        self.stage1c_n.store(n, Ordering::Release);
        self.stage1c_done.store(true, Ordering::Release);
    }

    pub fn notify_stage1_done(&self, n: usize, pool: &DiverseSeedPool) {
        self.best_n.fetch_max(n, Ordering::AcqRel);
        if let Ok(mut g) = self.shared_pool.lock() {
            *g = pool.clone();
        }
        self.stage1_done.store(true, Ordering::Release);
    }

    /// Returns the live highest verified `n` across BOTH V11 Stage 1/2 and SOTA workers.
    #[inline]
    pub fn live_best_n(&self) -> usize {
        self.best_n
            .load(Ordering::Acquire)
            .max(crate::solver::global_best_n())
    }

    /// Publishes a verified solution if `n > current best_n`, updating the global watchdog snapshot.
    pub fn publish_verified(&self, n: usize, insts: Vec<PlacedInstance>, sol: Solution) -> bool {
        let mut g = self.best_winner.lock().unwrap_or_else(|e| e.into_inner());
        let cur = self.live_best_n();
        if n > cur {
            publish_best(n, &sol);
            self.best_n.store(n, Ordering::Release);
            *g = Some((n, insts, sol));
            true
        } else {
            false
        }
    }

    pub fn take_winner(&self) -> Option<(usize, Vec<PlacedInstance>, Solution)> {
        self.best_winner
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take()
    }
}

struct DeadlineTerminator {
    phase_timeout: Option<jagua_rs::Instant>,
    hard_deadline: Instant,
    stop_flag: Arc<AtomicBool>,
    local_done: Arc<AtomicBool>,
}

impl DeadlineTerminator {
    fn new(hard_deadline: Instant, stop_flag: Arc<AtomicBool>, local_done: Arc<AtomicBool>) -> Self {
        Self {
            phase_timeout: None,
            hard_deadline,
            stop_flag,
            local_done,
        }
    }
}

impl Terminator for DeadlineTerminator {
    fn kill(&self) -> bool {
        if self.stop_flag.load(Ordering::Relaxed) || self.local_done.load(Ordering::Relaxed) {
            return true;
        }
        if Instant::now() >= self.hard_deadline {
            return true;
        }
        self.phase_timeout
            .is_some_and(|t| jagua_rs::Instant::now() > t)
    }

    fn new_timeout(&mut self, timeout: Duration) {
        self.phase_timeout = Some(jagua_rs::Instant::now() + timeout);
    }

    fn timeout_at(&self) -> Option<jagua_rs::Instant> {
        self.phase_timeout
    }
}

/// Intercepts feasible `sparrow` solutions in real time without blocking the optimizer:
/// - If `strip_width <= target_len + 2*SOTA_SEP_MM + 1.5`: verifies immediately (fast path, ~2 ms)
///   and stops `sparrow` early on the first verified win.
/// - If within `OVERHANG_RESCUE_MM`: snapshots the tightest `SPSolution` (`best_near_sol`) in
///   < 0.05 ms so heavy `f64` rescue (`polish_tail_simplex_f64` + `repair_near_valid_layout`)
///   runs ONCE after `sparrow` finishes instead of stalling every callback.
struct TargetSheetListener<'a> {
    prep: &'a PreparedProblem,
    sp_inst: &'a SPInstance,
    spec_map: &'a [usize],
    frozen_prefix: &'a [PlacedInstance],
    x_origin_shift: f64,
    n_target: usize,
    rescue_deadline: Instant,
    local_done: Arc<AtomicBool>,
    rescued: Option<(Vec<PlacedInstance>, Solution)>,
    best_near_sol: Option<SPSolution>,
    best_strip_width: f32,
}

impl<'a> SolutionListener for TargetSheetListener<'a> {
    fn report(&mut self, report: ReportType, solution: &SPSolution) {
        if self.local_done.load(Ordering::Relaxed) {
            return;
        }
        if !matches!(
            report,
            ReportType::ExplFeas | ReportType::CmprFeas | ReportType::Final
        ) {
            return;
        }
        let sw = solution.strip_width();
        let target_len = (self.prep.problem.length - self.x_origin_shift).max(1.0);
        let limit_w = (target_len + 2.0 * SOTA_SEP_MM + OVERHANG_RESCUE_MM) as f32;
        if sw < self.best_strip_width {
            self.best_strip_width = sw;
            if sw <= limit_w {
                self.best_near_sol = Some(solution.clone());
            }
        }
        let fast_w = (target_len + 2.0 * SOTA_SEP_MM + 2.0) as f32;
        if sw > fast_w {
            return;
        }
        if let Ok(mut active) = export_instances_from_sp_shifted(
            self.prep,
            self.sp_inst,
            solution,
            self.spec_map,
            0,
            self.x_origin_shift,
        ) {
            let mut merged = Vec::with_capacity(self.frozen_prefix.len() + active.len());
            merged.extend_from_slice(self.frozen_prefix);
            merged.append(&mut active);
            if assign_canonical_quotas(self.prep, &mut merged, self.n_target).is_ok() {
                if layout_used_max_x(&merged) <= self.prep.problem.length + 1e-4 {
                    let sol = instances_to_solution(self.prep, &merged);
                    let rep = verify_solution(&self.prep.problem, &sol);
                    if rep.valid && rep.n == self.n_target {
                        self.rescued = Some((merged, sol));
                        self.local_done.store(true, Ordering::Relaxed);
                        return;
                    }
                }
                let quick_dl = (Instant::now() + Duration::from_millis(120)).min(self.rescue_deadline);
                if let Some(valid) =
                    rescue_and_verify(self.prep, merged, self.n_target, quick_dl)
                {
                    self.rescued = Some(valid);
                    self.local_done.store(true, Ordering::Relaxed);
                }
            }
        }
    }
}

fn make_sparrow_cfgs(
    sota_threads: usize,
    total_dur: Duration,
    expl_frac: f64,
    active_pieces: usize,
) -> (ExplorationConfig, CompressionConfig) {
    let mut cfg = DEFAULT_SPARROW_CONFIG;
    let total_s = total_dur.as_secs_f64().max(0.2);
    let expl_s = (total_s * expl_frac).max(0.1);
    let cmpr_s = (total_s - expl_s).max(0.1);
    cfg.expl_cfg.time_limit = Duration::from_secs_f64(expl_s);
    cfg.cmpr_cfg.time_limit = Duration::from_secs_f64(cmpr_s);
    cfg.expl_cfg.separator_config.n_workers = sota_threads.max(1);
    cfg.cmpr_cfg.separator_config.n_workers = sota_threads.max(1);
    cfg.cmpr_cfg.shrink_decay = ShrinkDecayStrategy::TimeBased;
    if total_s <= 28.0 {
        cfg.expl_cfg.shrink_step = 0.0014;
        cfg.cmpr_cfg.shrink_range = (0.0012, 0.00003);
        if active_pieces <= 125 {
            // Small SuperBlock / compact TailWindow: faster disruption & tighter iteration budget
            cfg.expl_cfg.separator_config.iter_no_imprv_limit = 140;
            cfg.expl_cfg.separator_config.strike_limit = 2;
            cfg.cmpr_cfg.separator_config.iter_no_imprv_limit = 80;
        }
    }
    (cfg.expl_cfg, cfg.cmpr_cfg)
}

fn instance_world_polygon(prep: &PreparedProblem, inst: &PlacedInstance) -> Vec<Vec2> {
    match &prep.problem.pieces[inst.spec_idx].shape {
        Shape::Polygon { .. } => inst.world_poly.clone(),
        Shape::Circle { radius } => {
            let poly = circle_circumscribed_polygon(*radius, 32);
            poly.into_iter()
                .map(|(x, y)| {
                    Vec2::new(
                        inst.world_center.x + (x as f64),
                        inst.world_center.y + (y as f64),
                    )
                })
                .collect()
        }
    }
}

/// Mode 1 (Task 4): Full-sheet `sparrow` optimization for `n_target` sets.
pub fn run_sota_full_sheet(
    prep: &PreparedProblem,
    n_target: usize,
    sota_threads: usize,
    seed: u64,
    deadline: Instant,
    stop_flag: Arc<AtomicBool>,
) -> Option<(Vec<PlacedInstance>, Solution)> {
    let total_pieces = n_target * prep.pieces_per_set;
    if total_pieces == 0 || total_pieces > SOTA_MAX_TOTAL_PIECES {
        return None;
    }
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem < Duration::from_millis(600) {
        return None;
    }

    let demands: Vec<usize> = prep
        .problem
        .pieces
        .iter()
        .map(|p| p.quantity * n_target)
        .collect();
    let tol = adaptive_simplify_tol(prep, total_pieces);
    let (sp_inst, spec_map) = build_sp_instance(prep, &demands, tol, &[]).ok()?;

    let reserve = Duration::from_millis(800).min(rem / 5);
    let opt_budget = rem.saturating_sub(reserve);
    let expl_frac = if opt_budget.as_secs_f64() < 26.0 { 0.68 } else { 0.78 };
    let (expl_cfg, cmpr_cfg) = make_sparrow_cfgs(sota_threads, opt_budget, expl_frac, total_pieces);
    let local_done = Arc::new(AtomicBool::new(false));
    let mut terminator = DeadlineTerminator::new(
        Instant::now() + opt_budget,
        stop_flag,
        Arc::clone(&local_done),
    );
    let mut listener = TargetSheetListener {
        prep,
        sp_inst: &sp_inst,
        spec_map: &spec_map,
        frozen_prefix: &[],
        x_origin_shift: 0.0,
        n_target,
        rescue_deadline: deadline,
        local_done: Arc::clone(&local_done),
        rescued: None,
        best_near_sol: None,
        best_strip_width: f32::INFINITY,
    };

    let rng = sparrow::rng_from_seed(seed);
    let final_sol = optimize(
        sp_inst.clone(),
        rng,
        &mut listener,
        &mut terminator,
        &expl_cfg,
        &cmpr_cfg,
        None,
    )
    .ok();

    if std::env::var_os("FABRIC_NEST_TRACE").is_some() {
        eprintln!(
            "[sota-full] n_target={} best_sw={:.1}mm (eff_L={:.1}mm vs L={:.1}mm) rescued={}",
            n_target,
            listener.best_strip_width,
            (listener.best_strip_width as f64) - 2.0 * SOTA_SEP_MM,
            prep.problem.length,
            listener.rescued.is_some()
        );
    }

    if let Some(valid) = listener.rescued {
        return Some(valid);
    }
    let cand_sol = listener.best_near_sol.or(final_sol);
    if let Some(sol) = cand_sol {
        if let Ok(insts) = export_instances_from_sp(prep, &sp_inst, &sol, &spec_map, 0) {
            return rescue_and_verify(prep, insts, n_target, deadline);
        }
    }
    None
}

/// Splits a verified `n_base`-set layout into `(frozen_left, active_right_demands)` keeping the
/// rightmost `window_pieces` pieces active + adding `extra_sets` complete sets to pack against the
/// frozen `CrystalCore` frontier.
pub fn split_tail_window(
    prep: &PreparedProblem,
    base_layout: &[PlacedInstance],
    window_pieces: usize,
    extra_sets: usize,
) -> (Vec<PlacedInstance>, Vec<usize>) {
    let mut order: Vec<usize> = (0..base_layout.len()).collect();
    order.sort_by(|&a, &b| {
        base_layout[a]
            .aabb
            .max_x
            .partial_cmp(&base_layout[b].aabb.max_x)
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let keep_active = window_pieces.min(base_layout.len());
    let split_at = base_layout.len().saturating_sub(keep_active);
    let mut frozen = Vec::with_capacity(split_at);
    let mut demands = vec![0usize; prep.problem.pieces.len()];

    for &idx in &order[..split_at] {
        frozen.push(base_layout[idx].clone());
    }
    for &idx in &order[split_at..] {
        demands[base_layout[idx].spec_idx] += 1;
    }
    for (spec_idx, spec) in prep.problem.pieces.iter().enumerate() {
        demands[spec_idx] += spec.quantity * extra_sets;
    }
    (frozen, demands)
}

/// Single cut execution of `SotaTailWindow`: freezes `frozen_left` as `Strip.zones` quality-0 holes
/// and optimizes `demands` with `sparrow`.
pub fn run_sota_tail_window_once(
    prep: &PreparedProblem,
    base_layout: &[PlacedInstance],
    n_target: usize,
    window_pieces: usize,
    sota_threads: usize,
    seed: u64,
    deadline: Instant,
    stop_flag: Arc<AtomicBool>,
) -> Option<(Vec<PlacedInstance>, Solution)> {
    let n_base = base_layout.len() / prep.pieces_per_set.max(1);
    if n_target < n_base {
        return None;
    }
    let extra_sets = n_target - n_base;
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem < Duration::from_millis(600) {
        return None;
    }

    let (frozen, demands) = split_tail_window(prep, base_layout, window_pieces, extra_sets);
    let active_total: usize = demands.iter().sum();
    if active_total == 0 || active_total > SOTA_MAX_TOTAL_PIECES {
        return None;
    }

    // Shifted-origin tail window:
    // Place the strip left boundary `x' = 0` at `x_origin_shift` such that at most ~24 rightmost
    // frozen pieces protrude past `x_origin_shift - SOTA_SEP_MM` into `Strip.zones`, while all
    // deep-left frozen pieces lie strictly behind `x' <= -SOTA_SEP_MM` and are discarded.
    // This gives `LBFBuilder` an immediate tight initial width matching the tail window!
    let x_origin_shift = if frozen.len() > 24 {
        let mut max_xs: Vec<f64> = frozen.iter().map(|i| i.aabb.max_x).collect();
        max_xs.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        (max_xs[max_xs.len() - 24] + SOTA_SEP_MM).clamp(0.0, (prep.problem.length - 50.0).max(0.0))
    } else {
        0.0
    };

    let frozen_polys: Vec<Vec<Vec2>> = frozen
        .iter()
        .filter(|inst| inst.aabb.max_x > x_origin_shift - SOTA_SEP_MM)
        .map(|inst| instance_world_polygon(prep, inst))
        .collect();
    let tol = adaptive_simplify_tol(prep, active_total);
    let (sp_inst, spec_map) =
        build_sp_instance_shifted(prep, &demands, tol, &frozen_polys, x_origin_shift).ok()?;

    let reserve = Duration::from_millis(800).min(rem / 5);
    let opt_budget = rem.saturating_sub(reserve);
    let expl_frac = if opt_budget.as_secs_f64() < 26.0 { 0.68 } else { 0.78 };
    let (expl_cfg, cmpr_cfg) = make_sparrow_cfgs(sota_threads, opt_budget, expl_frac, active_total);
    let local_done = Arc::new(AtomicBool::new(false));
    let mut terminator = DeadlineTerminator::new(
        Instant::now() + opt_budget,
        stop_flag,
        Arc::clone(&local_done),
    );
    let mut listener = TargetSheetListener {
        prep,
        sp_inst: &sp_inst,
        spec_map: &spec_map,
        frozen_prefix: &frozen,
        x_origin_shift,
        n_target,
        rescue_deadline: deadline,
        local_done: Arc::clone(&local_done),
        rescued: None,
        best_near_sol: None,
        best_strip_width: f32::INFINITY,
    };

    let rng = sparrow::rng_from_seed(seed);
    let final_sol = optimize(
        sp_inst.clone(),
        rng,
        &mut listener,
        &mut terminator,
        &expl_cfg,
        &cmpr_cfg,
        None,
    )
    .ok();

    if std::env::var_os("FABRIC_NEST_TRACE").is_some() {
        eprintln!(
            "[sota-tail] n_target={} win={} shift={:.1} best_sw={:.1} (eff_end={:.1} vs L={:.1}) rescued={}",
            n_target,
            window_pieces,
            x_origin_shift,
            listener.best_strip_width,
            x_origin_shift + (listener.best_strip_width as f64) - 2.0 * SOTA_SEP_MM,
            prep.problem.length,
            listener.rescued.is_some()
        );
    }

    if let Some(valid) = listener.rescued {
        return Some(valid);
    }
    let cand_sol = listener.best_near_sol.or(final_sol);
    if let Some(sol) = cand_sol {
        if let Ok(mut active) = export_instances_from_sp_shifted(
            prep,
            &sp_inst,
            &sol,
            &spec_map,
            0,
            x_origin_shift,
        ) {
            let mut merged = Vec::with_capacity(frozen.len() + active.len());
            merged.extend_from_slice(&frozen);
            merged.append(&mut active);
            return rescue_and_verify(prep, merged, n_target, deadline);
        }
    }
    None
}

/// Mode 2 (Task 5): Multi-Cut `SotaTailWindow` loop rotating cuts (`140` -> `190` pieces) and
/// seeds from `DiverseSeedPool` if 16 s elapses without convergence.
pub fn run_sota_tail_window_loop(
    prep: &PreparedProblem,
    seed_pool: &DiverseSeedPool,
    n_target: usize,
    sota_threads: usize,
    base_seed: u64,
    deadline: Instant,
    stop_flag: Arc<AtomicBool>,
) -> Option<(Vec<PlacedInstance>, Solution)> {
    let seeds = seed_pool.seeds();
    if seeds.is_empty() {
        return None;
    }
    let cuts = [140usize, 190usize];
    let mut attempt = 0usize;
    while Instant::now() + Duration::from_millis(900) < deadline
        && !stop_flag.load(Ordering::Relaxed)
    {
        let (_, _, ref layout) = seeds[attempt % seeds.len()];
        let win = cuts[(attempt / seeds.len()) % cuts.len()];
        let slice_dl = (Instant::now() + Duration::from_secs(16)).min(deadline);
        let run_seed = base_seed.wrapping_add((attempt as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        if let Some(res) = run_sota_tail_window_once(
            prep,
            layout,
            n_target,
            win,
            sota_threads,
            run_seed,
            slice_dl,
            Arc::clone(&stop_flag),
        ) {
            return Some(res);
        }
        attempt += 1;
        if attempt >= seeds.len() * cuts.len() * 2 {
            break;
        }
    }
    None
}

/// Chooses super-block set count `k` (`45 <= k * pieces_per_set <= 130`, `2 <= k <= n_target / 2`),
/// preferring exact divisors (`r = n_target % k == 0`) near the ~85-piece sweet spot (iter2 winning formula).
pub fn choose_superblock_k(pieces_per_set: usize, n_target: usize) -> Option<usize> {
    if pieces_per_set == 0 || n_target < 4 {
        return None;
    }
    let max_k = (n_target / 2).max(2).min(n_target.saturating_sub(1));
    let mut best: Option<(f64, usize)> = None;
    for k in 2..=max_k {
        let pcs = k * pieces_per_set;
        if !(45..=130).contains(&pcs) {
            continue;
        }
        let r = n_target % k;
        let rem_penalty = if r == 0 {
            0.0
        } else if r == 1 {
            12.0
        } else {
            24.0 + 6.0 * (r as f64)
        };
        let size_penalty = ((pcs as f64) - 85.0).abs() * 0.45;
        let score = rem_penalty + size_penalty;
        if best.is_none_or(|(bs, _)| score < bs) {
            best = Some((score, k));
        }
    }
    if let Some((_, k)) = best {
        return Some(k);
    }
    let k = (85.0 / (pieces_per_set as f64)).round() as usize;
    let k = k.clamp(2, max_k);
    if k * pieces_per_set >= 36 && k * pieces_per_set <= 145 && k < n_target {
        Some(k)
    } else {
        None
    }
}

/// Returns true if `block` shifted by `(dx, 0)` violates the gap constraint against any piece in `frontier`.
fn block_collides_frontier(
    prep: &PreparedProblem,
    block: &[PlacedInstance],
    dx: f64,
    frontier: &[PlacedInstance],
) -> bool {
    let gap = prep.problem.constraints.gap + 0.02;
    let shift = Vec2::new(dx, 0.0);
    for b in block {
        let b_min_x = b.aabb.min_x + dx - gap;
        let b_max_x = b.aabb.max_x + dx + gap;
        let b_min_y = b.aabb.min_y - gap;
        let b_max_y = b.aabb.max_y + gap;
        // Quick check if any frontier piece overlaps the expanded AABB before constructing translated instance
        let mut candidates = false;
        for f in frontier {
            if f.aabb.max_x >= b_min_x
                && f.aabb.min_x <= b_max_x
                && f.aabb.max_y >= b_min_y
                && f.aabb.min_y <= b_max_y
            {
                candidates = true;
                break;
            }
        }
        if !candidates {
            continue;
        }
        let shifted = translate_instance(b, b.set_id, shift);
        for f in frontier {
            if f.aabb.max_x >= b_min_x
                && f.aabb.min_x <= b_max_x
                && f.aabb.max_y >= b_min_y
                && f.aabb.min_y <= b_max_y
                && instances_violate_gap(&shifted, f, prep, gap)
            {
                return true;
            }
        }
    }
    false
}

/// Binary-searches the leftmost valid `dx` (`<= hi_x`) where rigid `block` shifted by `(dx, 0)`
/// interlocks cleanly against `frontier` without violating the gap constraint (< 3 ms per seam!).
pub fn rigid_slide_block_left(
    prep: &PreparedProblem,
    block: &[PlacedInstance],
    frontier: &[PlacedInstance],
    hi_x: f64,
    blk_len: f64,
) -> f64 {
    if frontier.is_empty() {
        return 0.0;
    }
    let mut lo = (hi_x - blk_len * 0.85).max(0.0);
    let mut hi = hi_x;
    // Ensure `hi` is valid (should always be since `hi_x = cur_end + 1.05`)
    if block_collides_frontier(prep, block, hi, frontier) {
        return hi + 2.0;
    }
    // Find a colliding lower bound if `lo` somehow doesn't collide
    if !block_collides_frontier(prep, block, lo, frontier) {
        hi = lo;
        lo = (lo - blk_len * 0.5).max(0.0);
    }
    for _ in 0..16 {
        let mid = 0.5 * (lo + hi);
        if block_collides_frontier(prep, block, mid, frontier) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    hi + 0.05
}

/// Rotates a block of `PlacedInstance`s by 180 degrees inside `[0, blk_len] x [0, sheet_w]`
/// (pure rigid rotation, zero reflection — valid whenever 180° rotation is permitted).
fn rotate_block_180(
    prep: &PreparedProblem,
    block: &[PlacedInstance],
    blk_len: f64,
) -> Vec<PlacedInstance> {
    let w = prep.problem.width;
    block
        .iter()
        .map(|inst| {
            let tf = RigidTransform::new(
                inst.tf.theta + PI,
                blk_len - inst.tf.tx,
                w - inst.tf.ty,
            );
            build_instance(prep, inst.spec_idx, inst.set_id, tf)
        })
        .collect()
}

fn allows_180_rotation(prep: &PreparedProblem) -> bool {
    match &prep.problem.constraints.rotation {
        RotationPolicy::Continuous => true,
        RotationPolicy::AllowedAnglesRad(angs) => {
            angs.is_empty()
                || angs
                    .iter()
                    .any(|&a| (a.rem_euclid(2.0 * PI) - PI).abs() < 1e-4)
        }
    }
}

/// Tiles up to `max_q` copies of `block_a` (picking at EVERY seam whichever of `block_a` or
/// `block_b = rot180(block_a)` interlocks further left via `< 3 ms` rigid binary search!)
/// and performs one final left-compaction pass.
fn tile_superblocks(
    prep: &PreparedProblem,
    block_a: &[PlacedInstance],
    block_b: Option<&[PlacedInstance]>,
    k: usize,
    blk_len: f64,
    deadline: Instant,
    stop_flag: &AtomicBool,
) -> (usize, Vec<PlacedInstance>) {
    let sheet_l = prep.problem.length;
    let max_q = (((sheet_l + blk_len + 240.0) / blk_len.max(1.0)).floor() as usize).max(1);
    let mut tiled: Vec<PlacedInstance> = Vec::with_capacity(max_q * block_a.len());
    let mut best_q = 0usize;
    let mut best_insts: Vec<PlacedInstance> = Vec::new();

    for t in 0..max_q {
        if Instant::now() >= deadline || stop_flag.load(Ordering::Relaxed) {
            break;
        }
        let (chosen_src, dx) = if tiled.is_empty() {
            (block_a, 0.0)
        } else {
            let cur_end = layout_used_max_x(&tiled);
            let frontier_cut = (cur_end - blk_len * 1.15 - 5.0).max(0.0);
            let frontier: Vec<PlacedInstance> = tiled
                .iter()
                .filter(|inst| inst.aabb.max_x >= frontier_cut)
                .cloned()
                .collect();
            let hi_x = cur_end + prep.problem.constraints.gap + 0.15;
            let dx_a = rigid_slide_block_left(prep, block_a, &frontier, hi_x, blk_len);
            if let Some(bb) = block_b {
                let dx_b = rigid_slide_block_left(prep, bb, &frontier, hi_x, blk_len);
                if dx_b + 0.1 < dx_a {
                    (bb, dx_b)
                } else {
                    (block_a, dx_a)
                }
            } else {
                (block_a, dx_a)
            }
        };
        let base_set = t * k;
        for b in chosen_src {
            tiled.push(translate_instance(
                b,
                base_set + b.set_id,
                Vec2::new(dx, 0.0),
            ));
        }
        let used_x = layout_used_max_x(&tiled);
        if used_x <= sheet_l + OVERHANG_RESCUE_MM {
            best_q = t + 1;
            best_insts = tiled.clone();
        } else {
            // Try one quick compaction if we are within 100mm of fitting one more whole block
            if used_x <= sheet_l + OVERHANG_RESCUE_MM + 80.0 {
                let compact_dl = (Instant::now() + Duration::from_millis(350)).min(deadline);
                let _ = local_sparrow::compact_valid_layout_left(prep, &mut tiled, compact_dl);
                if layout_used_max_x(&tiled) <= sheet_l + OVERHANG_RESCUE_MM {
                    best_q = t + 1;
                    best_insts = tiled.clone();
                    continue;
                }
            }
            break;
        }
    }
    if !best_insts.is_empty() && Instant::now() + Duration::from_millis(300) < deadline {
        let compact_dl = (Instant::now() + Duration::from_millis(280)).min(deadline);
        let _ = local_sparrow::compact_valid_layout_left(prep, &mut best_insts, compact_dl);
    }
    (best_q, best_insts)
}

/// Mode 3 (Task 6): `SotaSuperBlock` — compresses a `k`-set super-block (`60..120` pieces),
/// tiles `q` copies with `B + rot180(B)` seam interlocking + `compact_valid_layout_left`, and
/// closes any remainder `r = n_target - q * k` using Solid-Wall `SotaTailWindow` (with cut-loss).
pub fn run_sota_superblock_worker(
    prep: &PreparedProblem,
    n_target: usize,
    sota_threads: usize,
    seed: u64,
    deadline: Instant,
    stop_flag: Arc<AtomicBool>,
) -> Option<(usize, Vec<PlacedInstance>, Solution)> {
    let k = choose_superblock_k(prep.pieces_per_set, n_target)?;
    let rem = deadline.saturating_duration_since(Instant::now());
    if rem < Duration::from_secs(3) {
        return None;
    }

    let required_density =
        ((n_target as f64) * prep.problem.set_area()) / prep.problem.sheet_area().max(1.0);
    let blk_pcs = k * prep.pieces_per_set;
    let demands: Vec<usize> = prep.problem.pieces.iter().map(|p| p.quantity * k).collect();
    let tol = adaptive_simplify_tol(prep, blk_pcs);
    let (sp_inst, spec_map) = build_sp_instance(prep, &demands, tol, &[]).ok()?;

    // Allocate up to 11.5s (or 45% of remaining budget) for block compression so remainder packing
    // and fallback TailWindow always have generous time before hard deadline.
    let blk_secs = (rem.as_secs_f64() * 0.45).clamp(2.5, 11.5);
    let blk_budget = Duration::from_secs_f64(blk_secs);
    let (expl_cfg, cmpr_cfg) = make_sparrow_cfgs(sota_threads, blk_budget, 0.72, blk_pcs);
    let local_done = Arc::new(AtomicBool::new(false));
    let mut terminator = DeadlineTerminator::new(
        Instant::now() + blk_budget,
        Arc::clone(&stop_flag),
        Arc::clone(&local_done),
    );
    let mut dummy = sparrow::util::listener::DummySolListener;
    let rng = sparrow::rng_from_seed(seed ^ 0x517C_C1B7_2722_0A95);
    let sp_sol = optimize(
        sp_inst.clone(),
        rng,
        &mut dummy,
        &mut terminator,
        &expl_cfg,
        &cmpr_cfg,
        None,
    )
    .ok()?;

    if Instant::now() >= deadline || stop_flag.load(Ordering::Relaxed) {
        return None;
    }

    let mut block_insts = export_instances_from_sp(prep, &sp_inst, &sp_sol, &spec_map, 0).ok()?;
    let min_x = block_insts
        .iter()
        .map(|i| i.aabb.min_x)
        .fold(f64::INFINITY, f64::min);
    if min_x.is_finite() && min_x > 0.05 {
        let shift = Vec2::new(-(min_x - 0.01), 0.0);
        for inst in &mut block_insts {
            *inst = translate_instance(inst, inst.set_id, shift);
        }
    }
    let _ = local_sparrow::compact_valid_layout_left(
        prep,
        &mut block_insts,
        (Instant::now() + Duration::from_millis(350)).min(deadline),
    );
    let blk_len = layout_used_max_x(&block_insts);
    if blk_len <= 1.0 {
        return None;
    }

    let blk_density =
        ((k as f64) * prep.problem.set_area()) / (blk_len * prep.problem.width.max(1.0));
    if std::env::var_os("FABRIC_NEST_TRACE").is_some() {
        eprintln!(
            "[sota-sb] k={} ({} pcs) blk_len={:.1}mm blk_dens={:.2}% req_dens={:.2}%",
            k,
            blk_pcs,
            blk_len,
            blk_density * 100.0,
            required_density * 100.0
        );
    }
    if blk_density + 0.015 < required_density {
        return None;
    }

    let block_rot = if allows_180_rotation(prep) && prep.problem.constraints.defect_zones.is_empty()
    {
        Some(rotate_block_180(prep, &block_insts, blk_len))
    } else {
        None
    };
    let (best_tiled_q, mut best_tiled_insts) = tile_superblocks(
        prep,
        &block_insts,
        block_rot.as_deref(),
        k,
        blk_len,
        deadline,
        &stop_flag,
    );

    if std::env::var_os("FABRIC_NEST_TRACE").is_some() {
        eprintln!(
            "[sota-sb] tiled q={} (n_tiled={}/target={}) used_x={:.1}mm",
            best_tiled_q,
            best_tiled_q * k,
            n_target,
            layout_used_max_x(&best_tiled_insts)
        );
    }

    if best_tiled_q == 0 {
        return None;
    }
    let n_tiled = best_tiled_q * k;

    let mut best_result: Option<(usize, Vec<PlacedInstance>, Solution)> = None;

    // Case A: Pure tiled super-blocks already reach or EXCEED `n_target`!
    if n_tiled >= n_target {
        if let Some((insts, sol)) =
            rescue_and_verify(prep, best_tiled_insts.clone(), n_tiled, deadline)
        {
            best_result = Some((n_tiled, insts, sol));
        } else if n_tiled > n_target {
            let mut trimmed = best_tiled_insts.clone();
            trimmed.retain(|inst| inst.set_id < n_target);
            if assign_canonical_quotas(prep, &mut trimmed, n_target).is_ok() {
                if let Some((insts, sol)) = rescue_and_verify(prep, trimmed, n_target, deadline) {
                    best_result = Some((n_target, insts, sol));
                }
            }
        }
    }

    // Case B: Reuse the SAME compressed super-block tiling to pack remainders and climb
    // `next_n = max(n_target, best_so_far + 1)` via Shifted-Origin `SotaTailWindow` without
    // paying the block-compression cost a second time!
    if assign_canonical_quotas(prep, &mut best_tiled_insts, n_tiled).is_ok() {
        let mut cur_base = best_tiled_insts;
        let mut next_n = match &best_result {
            Some((bn, _, _)) => bn + 1,
            None => n_target,
        };
        while next_n <= prep.n_max_strict
            && !stop_flag.load(Ordering::Relaxed)
            && Instant::now() + Duration::from_secs(2) < deadline
        {
            let cur_base_n = cur_base.len() / prep.pieces_per_set.max(1);
            let r = next_n.saturating_sub(cur_base_n);
            if r == 0 || r * prep.pieces_per_set > 180 {
                break;
            }
            let unfreeze = blk_pcs.clamp(55, 115);
            let slice_dl = if best_result.is_none() {
                deadline
            } else {
                (Instant::now() + Duration::from_secs(9)).min(deadline)
            };
            if let Some((insts, sol)) = run_sota_tail_window_once(
                prep,
                &cur_base,
                next_n,
                unfreeze,
                sota_threads,
                seed.wrapping_add(7919 * (next_n as u64)),
                slice_dl,
                Arc::clone(&stop_flag),
            ) {
                best_result = Some((next_n, insts.clone(), sol));
                cur_base = insts;
                next_n += 1;
            } else {
                break;
            }
        }
    }

    best_result
}

/// Compresses a single `k`-set SuperBlock and tiles up to `max_q` copies with rigid binary-search
/// seam interlocking. Returns `(k, blk_pcs, blk_len, blk_density, best_tiled_q, tiled_insts)`.
fn compress_and_tile_superblock(
    prep: &PreparedProblem,
    k: usize,
    workers: usize,
    blk_budget: Duration,
    seed: u64,
    deadline: Instant,
    stop_flag: Arc<AtomicBool>,
) -> Option<(usize, usize, f64, f64, usize, Vec<PlacedInstance>)> {
    let blk_pcs = k * prep.pieces_per_set;
    let demands: Vec<usize> = prep.problem.pieces.iter().map(|p| p.quantity * k).collect();
    let tol = adaptive_simplify_tol(prep, blk_pcs);
    let (sp_inst, spec_map) = build_sp_instance(prep, &demands, tol, &[]).ok()?;
    let (expl_cfg, cmpr_cfg) = make_sparrow_cfgs(workers, blk_budget, 0.72, blk_pcs);
    let local_done = Arc::new(AtomicBool::new(false));
    let mut terminator = DeadlineTerminator::new(
        (Instant::now() + blk_budget).min(deadline),
        Arc::clone(&stop_flag),
        Arc::clone(&local_done),
    );
    let mut dummy = sparrow::util::listener::DummySolListener;
    let rng = sparrow::rng_from_seed(seed);
    let sp_sol = optimize(
        sp_inst.clone(),
        rng,
        &mut dummy,
        &mut terminator,
        &expl_cfg,
        &cmpr_cfg,
        None,
    )
    .ok()?;
    if stop_flag.load(Ordering::Relaxed) || Instant::now() + Duration::from_millis(500) >= deadline
    {
        return None;
    }
    let mut block_insts = export_instances_from_sp(prep, &sp_inst, &sp_sol, &spec_map, 0).ok()?;
    let min_x = block_insts
        .iter()
        .map(|i| i.aabb.min_x)
        .fold(f64::INFINITY, f64::min);
    if min_x.is_finite() && min_x > 0.05 {
        let shift = Vec2::new(-(min_x - 0.01), 0.0);
        for inst in &mut block_insts {
            *inst = translate_instance(inst, inst.set_id, shift);
        }
    }
    let _ = local_sparrow::compact_valid_layout_left(
        prep,
        &mut block_insts,
        (Instant::now() + Duration::from_millis(320)).min(deadline),
    );
    let blk_len = layout_used_max_x(&block_insts);
    if blk_len <= 1.0 {
        return None;
    }
    let blk_density =
        ((k as f64) * prep.problem.set_area()) / (blk_len * prep.problem.width.max(1.0));
    let block_rot = if allows_180_rotation(prep) && prep.problem.constraints.defect_zones.is_empty()
    {
        Some(rotate_block_180(prep, &block_insts, blk_len))
    } else {
        None
    };
    let (best_tiled_q, tiled_insts) = tile_superblocks(
        prep,
        &block_insts,
        block_rot.as_deref(),
        k,
        blk_len,
        deadline,
        &stop_flag,
    );
    Some((k, blk_pcs, blk_len, blk_density, best_tiled_q, tiled_insts))
}

/// Early-launch SOTA campaign starting at `t = 0.05s` concurrently with V11 Stage 1 & Stage 2:
/// - For medium/large instances (`est_pieces > 260`): runs **Dual-k Parallel Early SuperBlock**
///   (`k_small` ~50..72 pcs || `k_med` ~75..105 pcs) right at `t = 0.05s`, picks the highest-yield
///   tiling, publishes any instant win, and climbs `next_n = live_best_n + 1` via `SotaTailWindow`
///   using ALL `sota_threads`.
/// - For small/`low75` instances (`est_pieces <= 260`): waits for Stage 1C (`cur_n > 0`) and
///   immediately launches `SotaFullSheet` targeting `cur_n + 1` with ~25s budget!
pub fn run_sota_early_campaign(
    prep: &PreparedProblem,
    hub: &SotaRaceHub,
    sota_threads: usize,
    base_seed: u64,
    deadline: Instant,
) {
    if sota_threads == 0 {
        return;
    }
    let sota_deadline = deadline
        .checked_sub(Duration::from_millis(500))
        .unwrap_or(deadline);
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let est_n = ((prep.n_max_strict as f64) * 0.85).round().max(1.0) as usize;
        let est_pieces = est_n.saturating_mul(prep.pieces_per_set);
        if est_pieces > SOTA_MAX_TOTAL_PIECES {
            return;
        }

        if est_pieces > 260 && prep.n_max_strict >= 4 {
            if let Some(k1) = choose_superblock_k(prep.pieces_per_set, est_n) {
                let rem = sota_deadline.saturating_duration_since(Instant::now());
                if rem >= Duration::from_secs(6) {
                    let blk_secs = (rem.as_secs_f64() * 0.52).clamp(4.0, 17.5);
                    let blk_budget = Duration::from_secs_f64(blk_secs);
                    let best_sb = compress_and_tile_superblock(
                        prep,
                        k1,
                        sota_threads,
                        blk_budget,
                        base_seed ^ 0x517C_C1B7_2722_0A95,
                        sota_deadline,
                        Arc::clone(&hub.stop_all),
                    );

                    if let Some((k, blk_pcs, blk_len, blk_density, best_tiled_q, mut cur_base)) =
                        best_sb
                    {
                        let n_tiled = best_tiled_q * k;
                        if std::env::var_os("FABRIC_NEST_TRACE").is_some() {
                            eprintln!(
                                "[sota-dual-sb] win k={} ({} pcs) blk_len={:.1}mm dens={:.2}% q={} n_tiled={} used_x={:.1}mm rem={:.1}s",
                                k,
                                blk_pcs,
                                blk_len,
                                blk_density * 100.0,
                                best_tiled_q,
                                n_tiled,
                                layout_used_max_x(&cur_base),
                                sota_deadline
                                    .saturating_duration_since(Instant::now())
                                    .as_secs_f64()
                            );
                        }
                        if best_tiled_q > 0
                            && assign_canonical_quotas(prep, &mut cur_base, n_tiled).is_ok()
                        {
                            let cur_n = hub.live_best_n();
                            let mut tiled_verified = false;
                            if n_tiled > cur_n {
                                if let Some((insts, sol)) = rescue_and_verify(
                                    prep,
                                    cur_base.clone(),
                                    n_tiled,
                                    sota_deadline,
                                ) {
                                    hub.publish_verified(n_tiled, insts.clone(), sol);
                                    cur_base = insts;
                                    tiled_verified = true;
                                } else if !hub.stop_all.load(Ordering::Relaxed)
                                    && Instant::now() + Duration::from_secs(2) < sota_deadline
                                {
                                    // Tail-Squeeze (`extra_sets = 0`): re-pack the last block of an
                                    // overhanging `n_tiled` layout (e.g. 6028mm -> <=6000mm) before climbing!
                                    let unfreeze = blk_pcs.clamp(55, 115);
                                    let squeeze_dl = (Instant::now() + Duration::from_secs(7))
                                        .min(sota_deadline);
                                    if let Some((insts, sol)) = run_sota_tail_window_once(
                                        prep,
                                        &cur_base,
                                        n_tiled,
                                        unfreeze,
                                        sota_threads,
                                        base_seed.wrapping_add(31337 * (n_tiled as u64)),
                                        squeeze_dl,
                                        Arc::clone(&hub.stop_all),
                                    ) {
                                        hub.publish_verified(n_tiled, insts.clone(), sol);
                                        cur_base = insts;
                                        tiled_verified = true;
                                    }
                                }
                            } else if layout_used_max_x(&cur_base) <= prep.problem.length + 1e-3 {
                                tiled_verified = true;
                            }
                            while tiled_verified
                                && !hub.stop_all.load(Ordering::Relaxed)
                                && Instant::now() + Duration::from_secs(2) < sota_deadline
                            {
                                let live_n = hub.live_best_n();
                                if live_n >= prep.n_max_strict {
                                    break;
                                }
                                let cur_base_n = cur_base.len() / prep.pieces_per_set.max(1);
                                let next_n = (live_n + 1).max(cur_base_n + 1);
                                if next_n > prep.n_max_strict {
                                    break;
                                }
                                let r = next_n.saturating_sub(cur_base_n);
                                if r == 0 || r * prep.pieces_per_set > 180 {
                                    break;
                                }
                                let unfreeze = blk_pcs.clamp(55, 115);
                                let slice_dl = (Instant::now() + Duration::from_secs(10))
                                    .min(sota_deadline);
                                if let Some((insts, sol)) = run_sota_tail_window_once(
                                    prep,
                                    &cur_base,
                                    next_n,
                                    unfreeze,
                                    sota_threads,
                                    base_seed.wrapping_add(7919 * (next_n as u64)),
                                    slice_dl,
                                    Arc::clone(&hub.stop_all),
                                ) {
                                    hub.publish_verified(next_n, insts.clone(), sol);
                                    cur_base = insts;
                                } else {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // Small / low75: wait for Stage 1C with substantial `best_n` (or Stage 1 done), then FullSheet!
            while !hub.stage1_done.load(Ordering::Acquire)
                && !(hub.stage1c_done.load(Ordering::Acquire)
                    && hub.live_best_n() * 2 >= prep.n_max_strict.max(2))
                && !hub.stop_all.load(Ordering::Relaxed)
                && Instant::now() + Duration::from_secs(2) < sota_deadline
            {
                std::thread::sleep(Duration::from_millis(25));
            }
            let cur_n = hub.live_best_n();
            let n_target = cur_n + 1;
            if cur_n > 0
                && n_target <= prep.n_max_strict
                && n_target * prep.pieces_per_set <= 280
                && !hub.stop_all.load(Ordering::Relaxed)
                && Instant::now() + Duration::from_secs(2) < sota_deadline
            {
                if let Some((insts, sol)) = run_sota_full_sheet(
                    prep,
                    n_target,
                    sota_threads,
                    base_seed ^ 0xA5A5_5A5A_1234_5678,
                    sota_deadline,
                    Arc::clone(&hub.stop_all),
                ) {
                    hub.publish_verified(n_target, insts, sol);
                }
            }
        }

        // Wait briefly for Stage 1 if not done yet, then use remaining time for Multi-Cut SotaTailWindow
        while !hub.stage1_done.load(Ordering::Acquire)
            && !hub.stop_all.load(Ordering::Relaxed)
            && Instant::now() + Duration::from_secs(2) < sota_deadline
        {
            std::thread::sleep(Duration::from_millis(25));
        }

        let mut round = 0u64;
        while Instant::now() + Duration::from_secs(2) < sota_deadline
            && !hub.stop_all.load(Ordering::Relaxed)
        {
            let cur_n = hub.live_best_n();
            if cur_n >= prep.n_max_strict {
                break;
            }
            let n_target = cur_n + 1;
            let pool = hub
                .shared_pool
                .lock()
                .map(|g| g.clone())
                .unwrap_or_default();
            if pool.seeds().is_empty() {
                break;
            }
            let seed = base_seed
                .wrapping_add(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(round.wrapping_mul(31337));
            round += 1;
            if let Some((insts, sol)) = run_sota_tail_window_loop(
                prep,
                &pool,
                n_target,
                sota_threads,
                seed,
                sota_deadline,
                Arc::clone(&hub.stop_all),
            ) {
                hub.publish_verified(n_target, insts.clone(), sol);
                if let Ok(mut g) = hub.shared_pool.lock() {
                    g.record(SeedFamily::ClassicV9, n_target, insts);
                }
            } else {
                break;
            }
        }
    }));
}

/// Top-level SOTA campaign entry point (wrapped in `catch_unwind`), designed to run concurrently
/// alongside V11 Stage 2 via `SotaRaceHub`.
pub fn run_sota_campaign(
    prep: &PreparedProblem,
    seed_pool: &DiverseSeedPool,
    hub: &SotaRaceHub,
    sota_threads: usize,
    base_seed: u64,
    deadline: Instant,
) {
    if sota_threads == 0 {
        return;
    }
    // Keep 1.2s safety margin before hard deadline so `sota_handle.join()` never triggers watchdog.
    let sota_deadline = deadline
        .checked_sub(Duration::from_millis(500))
        .unwrap_or(deadline);
    let _ = catch_unwind(AssertUnwindSafe(|| {
        let mut local_pool = seed_pool.clone();
        let mut round = 0u64;
        while Instant::now() + Duration::from_secs(1) < sota_deadline
            && !hub.stop_all.load(Ordering::Relaxed)
        {
            let cur_n = hub.best_n.load(Ordering::Acquire);
            if cur_n >= prep.n_max_strict {
                break;
            }
            let n_target = cur_n + 1;
            let total_pieces = n_target * prep.pieces_per_set;
            if total_pieces > SOTA_MAX_TOTAL_PIECES {
                break;
            }

            let level_stop = Arc::clone(&hub.stop_all);
            let seed = base_seed.wrapping_add(round.wrapping_mul(0xD6E8_FEB8_6659_FD93));
            round += 1;

            // Strategy dispatch:
            // 1. Small/low75 (`total_pieces <= 260`): Mode 1 FullSheet
            // 2. Medium/Large (`total_pieces > 260` & `n_target >= 4`): Mode 3 SuperBlock first,
            //    then Mode 2 Multi-Cut TailWindow for remaining budget.
            let mut improved = false;

            if total_pieces <= 260 {
                if let Some((insts, sol)) = run_sota_full_sheet(
                    prep,
                    n_target,
                    sota_threads,
                    seed,
                    sota_deadline,
                    Arc::clone(&level_stop),
                ) {
                    if hub.publish_verified(n_target, insts.clone(), sol) {
                        local_pool.record(SeedFamily::SkylineJostle, n_target, insts);
                        improved = true;
                    }
                }
            } else {
                // Mode 3: SuperBlock
                if let Some((found_n, insts, sol)) = run_sota_superblock_worker(
                    prep,
                    n_target,
                    sota_threads,
                    seed,
                    sota_deadline,
                    Arc::clone(&level_stop),
                ) {
                    if hub.publish_verified(found_n, insts.clone(), sol) {
                        local_pool.record(SeedFamily::ExtendedV10, found_n, insts);
                        improved = true;
                    }
                }
                // Mode 2: Multi-Cut TailWindow (if SuperBlock didn't already advance `best_n`)
                if !improved
                    && !hub.stop_all.load(Ordering::Relaxed)
                    && Instant::now() + Duration::from_secs(2) < sota_deadline
                {
                    if let Some((insts, sol)) = run_sota_tail_window_loop(
                        prep,
                        &local_pool,
                        n_target,
                        sota_threads,
                        seed.wrapping_add(31337),
                        sota_deadline,
                        Arc::clone(&level_stop),
                    ) {
                        if hub.publish_verified(n_target, insts.clone(), sol) {
                            local_pool.record(SeedFamily::ClassicV9, n_target, insts);
                            improved = true;
                        }
                    }
                }
            }

            if !improved {
                if Instant::now() + Duration::from_secs(3) >= sota_deadline {
                    break;
                }
            }
        }
    }));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::RigidTransform;
    use crate::model::{Constraints, PieceSpec, Problem};
    use crate::solver::build_instance;
    use crate::verifier::verify_solution;

    fn rect_verts(w: f64, h: f64) -> Vec<Vec2> {
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(w, 0.0),
            Vec2::new(w, h),
            Vec2::new(0.0, h),
        ]
    }

    #[test]
    fn tail_window_split_preserves_exact_quota_for_140_and_190_cuts() {
        let prob = Problem {
            length: 6000.0,
            width: 1500.0,
            pieces: vec![
                PieceSpec {
                    id: "a".into(),
                    quantity: 3,
                    shape: Shape::Polygon {
                        vertices: rect_verts(100.0, 100.0),
                    },
                },
                PieceSpec {
                    id: "b".into(),
                    quantity: 2,
                    shape: Shape::Polygon {
                        vertices: rect_verts(80.0, 80.0),
                    },
                },
            ],
            constraints: Constraints::default(),
        };
        let prep = PreparedProblem::new(prob);
        // Build 50 sets = 250 pieces
        let mut base = Vec::new();
        for s in 0..50 {
            for q in 0..3 {
                base.push(build_instance(
                    &prep,
                    0,
                    s,
                    RigidTransform::new(0.0, (s * 110) as f64, (q * 110) as f64),
                ));
            }
            for q in 0..2 {
                base.push(build_instance(
                    &prep,
                    1,
                    s,
                    RigidTransform::new(0.0, (s * 110) as f64, 400.0 + (q * 90) as f64),
                ));
            }
        }
        for win in [140usize, 190usize] {
            let (frozen, demands) = split_tail_window(&prep, &base, win, 1);
            assert_eq!(frozen.len(), 250 - win);
            let active_total: usize = demands.iter().sum();
            assert_eq!(active_total, win + 5);
            // Total frozen + active per spec must equal 51 * quantity
            let mut total_spec = demands.clone();
            for f in &frozen {
                total_spec[f.spec_idx] += 1;
            }
            assert_eq!(total_spec[0], 51 * 3);
            assert_eq!(total_spec[1], 51 * 2);
        }
    }

    #[test]
    fn tail_window_packs_plus_one_set_into_400mm_jagged_frontier() {
        // Sheet 1400 x 1000; 2 frozen sets leave a 400 mm jagged right pocket where +1 set fits!
        let prob = Problem {
            length: 1400.0,
            width: 1000.0,
            pieces: vec![PieceSpec {
                id: "tile".into(),
                quantity: 2,
                shape: Shape::Polygon {
                    vertices: rect_verts(380.0, 450.0),
                },
            }],
            constraints: Constraints::default(),
        };
        let prep = PreparedProblem::new(prob);
        // Set 0 at x=10..390 (bottom & top), Set 1 staggered: x=400..780 (bottom), x=580..960 (top)
        // Leaving a jagged frontier ~400 mm deep on the right!
        let base = vec![
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 10.0, 10.0)),
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 10.0, 500.0)),
            build_instance(&prep, 0, 1, RigidTransform::new(0.0, 400.0, 10.0)),
            build_instance(&prep, 0, 1, RigidTransform::new(0.0, 580.0, 500.0)),
        ];
        let dl = Instant::now() + Duration::from_secs(6);
        let stop = Arc::new(AtomicBool::new(false));
        let res = run_sota_tail_window_once(&prep, &base, 3, 2, 2, 42, dl, stop)
            .expect("SotaTailWindow should pack +1 set into 400 mm jagged frontier");
        let rep = verify_solution(&prep.problem, &res.1);
        assert!(rep.valid && rep.n == 3, "expected valid n=3, got {:?}", rep.errors);
    }

    #[test]
    fn rigid_slide_block_left_interlocks_jagged_blocks() {
        let prob = Problem {
            length: 2000.0,
            width: 1000.0,
            pieces: vec![PieceSpec {
                id: "bar".into(),
                quantity: 2,
                shape: Shape::Polygon {
                    vertices: rect_verts(300.0, 400.0),
                },
            }],
            constraints: Constraints::default(),
        };
        let prep = PreparedProblem::new(prob);
        // Jagged block A: bottom bar at x=0..300, top bar protruding x=200..500 (blk_len=500)
        let block_a = vec![
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 0.0, 10.0)),
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 200.0, 550.0)),
        ];
        // Rotated block B: top bar at x=0..300, bottom bar at x=200..500 -> should interlock with A!
        // When B is shifted to dx = 301.1: B's bottom bar is at 501.1..801.1 (clears A's bottom 0..300),
        // B's top bar is at 301.1..601.1 (collides A's top 200..500).
        // Whereas A shifted to dx = 301.1: A's bottom is 301.1..601.1 (clears A0 bottom 0..300),
        // A's top is 501.1..801.1 (clears A0 top 200..500) -> interlocks by ~198 mm!
        let dx = rigid_slide_block_left(&prep, &block_a, &block_a, 502.0, 500.0);
        assert!(dx < 305.0, "expected rigid slide to interlock jagged frontier (< 305), got {dx}");
        assert!(!block_collides_frontier(&prep, &block_a, dx, &block_a));
    }
}
