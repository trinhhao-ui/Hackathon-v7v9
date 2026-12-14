//! Bridge between `fabric-nest` (`f64` exact geometry + verifier) and vendored `sparrow`/`jagua-rs` (`f32` SOTA SPP).
//!
//! Geometry contract:
//! - `min_item_separation = SOTA_SEP_MM` (`1.016 mm`): `jagua-rs` inflates each item by `+s/2` and
//!   deflates the strip container by `-s/2`.
//! - `strip_height = W + 2 * s`: usable deflated height is `W + s`, matching an inflated piece of
//!   height `W` (exact-fit `W = 1500` or circle `R = 750`).
//! - Export shifts every placement by `(-s, -s)` back into `[0, L] x [0, W]`.
//! - Near-valid / slight-overhang (`<= L + OVERHANG_RESCUE_MM`) solutions are rescued in `f64` via
//!   `polish_tail_simplex_f64` + `repair_near_valid_layout` + `compact_valid_layout_left` and gated by
//!   `verify_solution`.

use std::f64::consts::PI;
use std::sync::Arc;
use std::time::{Duration, Instant};

use jagua_rs::entities::InferiorQualityZone;
use jagua_rs::geometry::primitives::SPolygon;
use jagua_rs::geometry::shape_modification::{ShapeModifyConfig, ShapeModifyMode};
use jagua_rs::geometry::{DTransformation, OriginalShape};
use jagua_rs::io::ext_repr::{
    ExtItem as JaguaExtItem, ExtOrientation, ExtRotation, ExtSPolygon, ExtShape,
};
use jagua_rs::io::import::{ext_to_int_transformation, Importer};
use jagua_rs::probs::spp::entities::{SPInstance, SPPlacement, SPProblem, SPSolution, Strip};
use jagua_rs::probs::spp::io::ext_repr::{ExtItem as SpExtItem, ExtSPInstance};
use sparrow::config::DEFAULT_SPARROW_CONFIG;

use crate::geom::{RigidTransform, Vec2};
use crate::model::{RotationPolicy, Shape, Solution};
use crate::solver::loss::LayoutState;
use crate::solver::sparrow as local_sparrow;
use crate::solver::{
    build_instance, instances_to_solution, layout_used_max_x, PlacedInstance, PreparedProblem,
    STAGE2_SHEET_MARGIN,
};
use crate::verifier::verify_solution;

/// Item separation passed to `jagua-rs` (`1.0 mm` required gap + `0.016 mm` f32/simplification margin).
pub const SOTA_SEP_MM: f64 = 1.016;
/// Maximum right-edge overhang (mm) eligible for `f64` rescue + Tail Simplex compaction.
pub const OVERHANG_RESCUE_MM: f64 = 42.0;
/// Circumscribed polygon sides used to approximate circles for `jagua-rs`.
pub const CIRCLE_POLY_SIDES: usize = 48;

/// Adaptive polygon simplification tolerance for `jagua-rs`:
/// - `0.0005` for small or tight-width instances (preserves fine interlocking teeth & exact fits).
/// - `0.0015` for larger instances (faster CDE queries).
pub fn adaptive_simplify_tol(prep: &PreparedProblem, total_pieces: usize) -> f32 {
    let w = prep.problem.width;
    let tight_piece = prep
        .pieces
        .iter()
        .any(|p| p.bounding_radius * 2.0 >= w * 0.90);
    if total_pieces <= 120 || tight_piece {
        0.0005
    } else {
        0.0015
    }
}

/// Circumscribed `sides`-gon around `(0, 0)` enclosing a circle of `radius`.
pub fn circle_circumscribed_polygon(radius: f64, sides: usize) -> Vec<(f32, f32)> {
    let m = sides.max(12);
    let r_out = radius / (PI / (m as f64)).cos();
    (0..m)
        .map(|i| {
            let ang = 2.0 * PI * (i as f64) / (m as f64);
            ((r_out * ang.cos()) as f32, (r_out * ang.sin()) as f32)
        })
        .collect()
}

fn ensure_ccw_f32(pts: &mut Vec<(f32, f32)>) {
    if pts.len() < 3 {
        return;
    }
    let mut area2 = 0.0_f64;
    for i in 0..pts.len() {
        let (x0, y0) = pts[i];
        let (x1, y1) = pts[(i + 1) % pts.len()];
        area2 += (x0 as f64) * (y1 as f64) - (x1 as f64) * (y0 as f64);
    }
    if area2 < 0.0 {
        pts.reverse();
    }
}

fn build_obstacle_zone(
    prep: &PreparedProblem,
    frozen_obstacles_world: &[Vec<Vec2>],
    x_origin_shift: f64,
    sep: f32,
) -> Option<InferiorQualityZone> {
    let mut shapes: Vec<OriginalShape> = Vec::new();
    let mut push_poly = |verts: &[Vec2]| {
        if verts.len() < 3 {
            return;
        }
        let max_x = verts.iter().map(|v| v.x).fold(f64::NEG_INFINITY, f64::max);
        if max_x <= x_origin_shift - (sep as f64) {
            return;
        }
        let mut pts: Vec<(f32, f32)> = verts
            .iter()
            .map(|v| (((v.x - x_origin_shift) as f32) + sep, (v.y as f32) + sep))
            .collect();
        ensure_ccw_f32(&mut pts);
        if let Ok(sp) = SPolygon::new(pts.into_iter().map(Into::into).collect()) {
            shapes.push(OriginalShape {
                shape: sp,
                pre_transform: DTransformation::empty(),
                modify_mode: ShapeModifyMode::Inflate,
                modify_config: ShapeModifyConfig {
                    offset: Some(sep * 0.5),
                    simplify_tolerance: Some(0.002),
                    narrow_concavity_cutoff: None,
                },
            });
        }
    };

    for dz in &prep.problem.constraints.defect_zones {
        push_poly(dz);
    }
    for obs in frozen_obstacles_world {
        push_poly(obs);
    }

    if shapes.is_empty() {
        None
    } else {
        InferiorQualityZone::new(0, shapes, DEFAULT_SPARROW_CONFIG.cde_config.item_surrogate_config)
            .ok()
    }
}

/// Builds a `jagua-rs` `SPInstance` from `PreparedProblem`, per-spec `demands`, and optional
/// world-space `frozen_obstacles` (in addition to `problem.constraints.defect_zones`).
///
/// `x_origin_shift` shifts the strip's left edge to `x = x_origin_shift` in world coordinates,
/// discarding frozen obstacles strictly behind `x_origin_shift - SOTA_SEP_MM` so `LBFBuilder`
/// operates directly on the tail window width instead of the full sheet length.
pub fn build_sp_instance(
    prep: &PreparedProblem,
    demands: &[usize],
    simplify_tol: f32,
    frozen_obstacles_world: &[Vec<Vec2>],
) -> Result<(SPInstance, Vec<usize>), String> {
    build_sp_instance_shifted(prep, demands, simplify_tol, frozen_obstacles_world, 0.0)
}

pub fn build_sp_instance_shifted(
    prep: &PreparedProblem,
    demands: &[usize],
    simplify_tol: f32,
    frozen_obstacles_world: &[Vec<Vec2>],
    x_origin_shift: f64,
) -> Result<(SPInstance, Vec<usize>), String> {
    let sep = SOTA_SEP_MM as f32;
    let rotation = match &prep.problem.constraints.rotation {
        RotationPolicy::Continuous => ExtRotation::Continuous {},
        RotationPolicy::AllowedAnglesRad(angs) if !angs.is_empty() => ExtRotation::Discrete {
            angles: angs.iter().map(|&r| r.to_degrees() as f32).collect(),
        },
        _ => ExtRotation::Continuous {},
    };
    let reflection_axes = if prep.problem.constraints.allow_flip {
        vec![0.0_f32]
    } else {
        Vec::new()
    };

    let mut ext_items: Vec<SpExtItem> = Vec::new();
    let mut spec_map: Vec<usize> = Vec::new();
    for (spec_idx, &qty) in demands.iter().enumerate() {
        if qty == 0 {
            continue;
        }
        let spec = &prep.problem.pieces[spec_idx];
        let mut pts: Vec<(f32, f32)> = match &spec.shape {
            Shape::Polygon { .. } => {
                let src = if !prep.pieces[spec_idx].clean_poly.is_empty() {
                    &prep.pieces[spec_idx].clean_poly
                } else if let Shape::Polygon { vertices } = &spec.shape {
                    vertices
                } else {
                    unreachable!()
                };
                src.iter().map(|v| (v.x as f32, v.y as f32)).collect()
            }
            Shape::Circle { radius } => circle_circumscribed_polygon(*radius, CIRCLE_POLY_SIDES),
        };
        ensure_ccw_f32(&mut pts);
        ext_items.push(SpExtItem {
            base: JaguaExtItem {
                id: spec_idx as u64,
                orientation: ExtOrientation {
                    rotation: rotation.clone(),
                    reflection_axes: reflection_axes.clone(),
                },
                shape: ExtShape::SimplePolygon(ExtSPolygon(pts)),
                min_quality: None,
            },
            demand: qty as u64,
        });
        spec_map.push(spec_idx);
    }
    if ext_items.is_empty() {
        return Err("build_sp_instance: zero total demand".to_string());
    }

    // Add tiny 0.004 mm f32 slack so exact-width pieces (W = 1500 or circle R = 750) never
    // fail f32 height checks after +sep/2 inflation and -sep/2 container deflation.
    let strip_height = (prep.problem.width as f32) + 2.0 * sep + 0.004;
    let ext_inst = ExtSPInstance {
        name: "fabric_nest_sota".to_string(),
        min_item_separation: sep,
        items: ext_items,
        strip_height,
    };

    let cfg = DEFAULT_SPARROW_CONFIG;
    let importer = Importer::new(
        cfg.cde_config,
        Some(simplify_tol),
        cfg.narrow_concavity_cutoff_ratio,
    );
    let mut sp_inst = jagua_rs::probs::spp::io::import_instance(&importer, &ext_inst)
        .map_err(|e| format!("import_instance failed: {e}"))?;

    if let Some(zone) = build_obstacle_zone(prep, frozen_obstacles_world, x_origin_shift, sep) {
        let mut strip: Strip = sp_inst.base_strip.clone();
        strip.set_zones(vec![zone]);
        sp_inst = SPInstance::new(
            sp_inst
                .items
                .iter()
                .map(|(it, q)| (Arc::clone(it), *q))
                .collect(),
            strip,
        );
    }

    Ok((sp_inst, spec_map))
}

/// Converts a `jagua-rs` `SPSolution` into `fabric-nest` `PlacedInstance`s in `f64` world space
/// (shifted by `(-SOTA_SEP_MM, -SOTA_SEP_MM)`).
///
/// Rejects reflected placements when `!prep.problem.constraints.allow_flip`.
pub fn export_instances_from_sp(
    prep: &PreparedProblem,
    sp_inst: &SPInstance,
    sp_sol: &SPSolution,
    spec_map: &[usize],
    base_set_id: usize,
) -> Result<Vec<PlacedInstance>, String> {
    export_instances_from_sp_shifted(prep, sp_inst, sp_sol, spec_map, base_set_id, 0.0)
}

pub fn export_instances_from_sp_shifted(
    prep: &PreparedProblem,
    sp_inst: &SPInstance,
    sp_sol: &SPSolution,
    spec_map: &[usize],
    base_set_id: usize,
    x_origin_shift: f64,
) -> Result<Vec<PlacedInstance>, String> {
    let mut counts = vec![0usize; prep.problem.pieces.len()];
    let mut out = Vec::with_capacity(sp_sol.layout_snapshot().placed_items().len());
    for (_, pi) in sp_sol.layout_snapshot().placed_items().iter() {
        let item_idx = pi.item().idx();
        let spec_idx = *spec_map
            .get(item_idx)
            .ok_or_else(|| format!("invalid sp item_idx {}", item_idx))?;
        let item = sp_inst.item(item_idx);
        // Convert internal transformation back to original item coordinates
        let ext_dt = jagua_rs::io::export::int_to_ext_transformation(
            &pi.d_transf(),
            &item.shape_orig().pre_transform,
        );
        if ext_dt.reflected && !prep.problem.constraints.allow_flip {
            return Err("reflected placement emitted while allow_flip=false".to_string());
        }
        let qty = prep.problem.pieces[spec_idx].quantity.max(1);
        let set_id = base_set_id + counts[spec_idx] / qty;
        counts[spec_idx] += 1;
        let (tx_f32, ty_f32) = ext_dt.translation();
        let tf = RigidTransform::new(
            ext_dt.rotation() as f64,
            (tx_f32 as f64) - SOTA_SEP_MM + x_origin_shift,
            (ty_f32 as f64) - SOTA_SEP_MM,
        );
        out.push(build_instance(prep, spec_idx, set_id, tf));
    }
    Ok(out)
}

/// Builds a warm-start `SPSolution` from existing `fabric-nest` `PlacedInstance`s.
pub fn warm_start_solution(
    sp_inst: &SPInstance,
    spec_map: &[usize],
    instances: &[PlacedInstance],
    min_strip_width: f32,
) -> Result<SPSolution, String> {
    let mut sp_prob = SPProblem::new(sp_inst.clone())
        .map_err(|e| format!("SPProblem::new failed: {e}"))?;
    let max_x = layout_used_max_x(instances);
    let init_w = ((max_x + 2.0 * SOTA_SEP_MM + 4.0) as f32).max(min_strip_width);
    sp_prob
        .change_strip_width(init_w)
        .map_err(|e| format!("change_strip_width failed: {e}"))?;

    for inst in instances {
        let sp_item_idx = spec_map
            .iter()
            .position(|&s| s == inst.spec_idx)
            .ok_or_else(|| format!("spec_idx {} missing from sp_inst", inst.spec_idx))?;
        if sp_prob.item_demand_qtys()[sp_item_idx] == 0 {
            return Err(format!("warm_start demand exceeded for spec {}", inst.spec_idx));
        }
        let ext_dt = DTransformation::new(
            inst.tf.theta as f32,
            (
                (inst.tf.tx + SOTA_SEP_MM) as f32,
                (inst.tf.ty + SOTA_SEP_MM) as f32,
            ),
        );
        let item = sp_inst.item(sp_item_idx);
        let int_dt = ext_to_int_transformation(&ext_dt, &item.shape_orig().pre_transform);
        sp_prob.place_item(SPPlacement {
            item_idx: sp_item_idx,
            d_transf: int_dt,
        });
    }
    Ok(sp_prob.save())
}

/// Checks exact piece quota for `n_sets` complete sets and canonicalizes `set_id`s to `0..n_sets`.
pub fn assign_canonical_quotas(
    prep: &PreparedProblem,
    instances: &mut [PlacedInstance],
    n_sets: usize,
) -> Result<(), String> {
    if instances.len() != n_sets * prep.pieces_per_set {
        return Err(format!(
            "piece count {} != expected {} ({} sets * {})",
            instances.len(),
            n_sets * prep.pieces_per_set,
            n_sets,
            prep.pieces_per_set
        ));
    }
    let mut counts = vec![0usize; prep.problem.pieces.len()];
    for inst in instances.iter_mut() {
        let qty = prep.problem.pieces[inst.spec_idx].quantity;
        let expected = qty * n_sets;
        if counts[inst.spec_idx] >= expected {
            return Err(format!(
                "quota exceeded for spec {} ({} > {})",
                inst.spec_idx,
                counts[inst.spec_idx] + 1,
                expected
            ));
        }
        inst.set_id = counts[inst.spec_idx] / qty;
        counts[inst.spec_idx] += 1;
    }
    for (spec_idx, &cnt) in counts.iter().enumerate() {
        let expected = prep.problem.pieces[spec_idx].quantity * n_sets;
        if cnt != expected {
            return Err(format!(
                "quota mismatch for spec {}: got {}, expected {}",
                spec_idx, cnt, expected
            ));
        }
    }
    Ok(())
}

/// Fine-grained `f64` coordinate/simplex polish on pieces in the rightmost `tail_band_mm` (`350 mm`)
/// region to squeeze out small right-edge overhangs (`<= 28 mm`) while keeping loss zero.
pub fn polish_tail_simplex_f64(
    prep: &PreparedProblem,
    instances: &mut [PlacedInstance],
    tail_band_mm: f64,
    max_time: Duration,
    deadline: Instant,
) -> f64 {
    if instances.is_empty() {
        return 0.0;
    }
    let stop = (Instant::now() + max_time).min(deadline);
    let mut cur_max_x = layout_used_max_x(instances);
    let cut_x = (cur_max_x - tail_band_mm).max(0.0);

    let mut tail_indices: Vec<usize> = instances
        .iter()
        .enumerate()
        .filter(|(_, inst)| inst.aabb.max_x >= cut_x)
        .map(|(i, _)| i)
        .collect();
    if tail_indices.is_empty() {
        return cur_max_x;
    }
    // Process from leftmost in the tail band to rightmost so pieces pack tightly against the interior
    tail_indices.sort_by(|&a, &b| {
        instances[a]
            .aabb
            .min_x
            .partial_cmp(&instances[b].aabb.min_x)
            .unwrap()
    });

    let mut state = LayoutState::new(prep, instances.to_vec(), cur_max_x.max(prep.problem.length));
    let continuous_rot = matches!(prep.problem.constraints.rotation, RotationPolicy::Continuous);
    let steps_xy = [8.0_f64, 3.0, 1.0, 0.35, 0.10, 0.03];
    let steps_th = [0.06_f64, 0.02, 0.006, 0.002];

    for _pass in 0..3 {
        if Instant::now() >= stop {
            break;
        }
        let mut moved_any = false;
        for &idx in &tail_indices {
            if Instant::now() >= stop {
                break;
            }
            let cur_tf = state.instances[idx].tf;
            let base_loss = state
                .eval_piece_at_bounded(prep, idx, cur_tf, f64::INFINITY)
                .map(|(_, raw)| raw)
                .unwrap_or(0.0);
            let mut best_tf = cur_tf;
            let mut best_max_x = state.instances[idx].aabb.max_x;
            let mut best_loss = base_loss;

            // 1. Directional left & diagonal nudges (simplex-like pattern search)
            for &step in &steps_xy {
                let dirs = [
                    (-step, 0.0),
                    (-step, step * 0.5),
                    (-step, -step * 0.5),
                    (-step * 0.7, step),
                    (-step * 0.7, -step),
                    (0.0, step * 0.5),
                    (0.0, -step * 0.5),
                ];
                for (dx, dy) in dirs {
                    let cand_tf = RigidTransform::new(best_tf.theta, best_tf.tx + dx, best_tf.ty + dy);
                    if let Some((_, l)) = state.eval_piece_at_bounded(prep, idx, cand_tf, best_loss + 1e-6) {
                        if l <= best_loss + 1e-9 {
                            let cand_inst = build_instance(
                                prep,
                                state.instances[idx].spec_idx,
                                state.instances[idx].set_id,
                                cand_tf,
                            );
                            let better = l + 1e-6 < best_loss
                                || (l <= 1e-9 && cand_inst.aabb.max_x + 1e-3 < best_max_x);
                            if better {
                                best_tf = cand_tf;
                                best_max_x = cand_inst.aabb.max_x;
                                best_loss = l;
                                state.move_piece(prep, idx, cand_tf);
                                moved_any = true;
                            }
                        }
                    }
                }
            }

            // 2. Micro-rotation + left-shift coupling when continuous rotation is allowed
            if continuous_rot {
                for &dth in &steps_th {
                    for sgn in [-1.0_f64, 1.0_f64] {
                        let cand_tf = RigidTransform::new(best_tf.theta + sgn * dth, best_tf.tx - 0.25, best_tf.ty);
                        if let Some((_, l)) = state.eval_piece_at_bounded(prep, idx, cand_tf, best_loss + 1e-6) {
                            if l <= best_loss + 1e-9 {
                                let cand_inst = build_instance(
                                    prep,
                                    state.instances[idx].spec_idx,
                                    state.instances[idx].set_id,
                                    cand_tf,
                                );
                                let better = l + 1e-6 < best_loss
                                    || (l <= 1e-9 && cand_inst.aabb.max_x + 1e-3 < best_max_x);
                                if better {
                                    best_tf = cand_tf;
                                    best_max_x = cand_inst.aabb.max_x;
                                    best_loss = l;
                                    state.move_piece(prep, idx, cand_tf);
                                    moved_any = true;
                                }
                            }
                        }
                    }
                }
            }
        }
        cur_max_x = layout_used_max_x(&state.instances);
        if !moved_any {
            break;
        }
    }

    instances.clone_from_slice(&state.instances);
    cur_max_x
}

/// Full `f32 -> f64` rescue pipeline:
/// 1. Quota check + canonical `set_id` assignment.
/// 2. Reject if overhang exceeds `OVERHANG_RESCUE_MM` (`28 mm`).
/// 3. Fast path: direct `verify_solution` if already inside `[0, L]`.
/// 4. Compaction path: `compact_valid_layout_left` + `polish_tail_simplex_f64` (`350 mm` tail).
/// 5. Repair path: `local_sparrow::repair_near_valid_layout` (`f64`) -> `verify_solution`.
pub fn rescue_and_verify(
    prep: &PreparedProblem,
    mut instances: Vec<PlacedInstance>,
    n_sets: usize,
    deadline: Instant,
) -> Option<(Vec<PlacedInstance>, Solution)> {
    if assign_canonical_quotas(prep, &mut instances, n_sets).is_err() {
        return None;
    }
    let sheet_l = prep.problem.length;
    let max_x = layout_used_max_x(&instances);
    if max_x > sheet_l + OVERHANG_RESCUE_MM {
        return None;
    }

    // 1. Direct verification fast path
    if max_x <= sheet_l + 1e-4 {
        let sol = instances_to_solution(prep, &instances);
        let rep = verify_solution(&prep.problem, &sol);
        if rep.valid && rep.n == n_sets {
            return Some((instances, sol));
        }
    }

    // 2. Left-gravity compaction + 350 mm Tail Simplex squeeze in f64
    let mut work = instances.clone();
    if work.iter().all(|i| i.aabb.min_x >= -1.0 && i.aabb.min_y >= -1.0) {
        let compact_cap = if work.len() > 200 {
            Duration::from_millis(140)
        } else {
            Duration::from_millis(320)
        };
        let _ = local_sparrow::compact_valid_layout_left(
            prep,
            &mut work,
            (Instant::now() + compact_cap).min(deadline),
        );
    }
    if layout_used_max_x(&work) > sheet_l - 1e-3 && Instant::now() < deadline {
        polish_tail_simplex_f64(prep, &mut work, 400.0, Duration::from_millis(450), deadline);
    }
    if layout_used_max_x(&work) <= sheet_l + 1e-4 {
        let sol = instances_to_solution(prep, &work);
        let rep = verify_solution(&prep.problem, &sol);
        if rep.valid && rep.n == n_sets {
            return Some((work, sol));
        }
    }

    // 3. Clamp overhanging pieces gently into sheet and run exact f64 near-valid repair
    for inst in &mut work {
        if inst.aabb.max_x > sheet_l - STAGE2_SHEET_MARGIN {
            let shift_x = (sheet_l - STAGE2_SHEET_MARGIN) - inst.aabb.max_x;
            let tf = RigidTransform::new(inst.tf.theta, inst.tf.tx + shift_x, inst.tf.ty);
            *inst = build_instance(prep, inst.spec_idx, inst.set_id, tf);
        }
        if inst.aabb.min_x < STAGE2_SHEET_MARGIN {
            let shift_x = STAGE2_SHEET_MARGIN - inst.aabb.min_x;
            let tf = RigidTransform::new(inst.tf.theta, inst.tf.tx + shift_x, inst.tf.ty);
            *inst = build_instance(prep, inst.spec_idx, inst.set_id, tf);
        }
        if inst.aabb.min_y < STAGE2_SHEET_MARGIN {
            let shift_y = STAGE2_SHEET_MARGIN - inst.aabb.min_y;
            let tf = RigidTransform::new(inst.tf.theta, inst.tf.tx, inst.tf.ty + shift_y);
            *inst = build_instance(prep, inst.spec_idx, inst.set_id, tf);
        }
        if inst.aabb.max_y > prep.problem.width - STAGE2_SHEET_MARGIN {
            let shift_y = (prep.problem.width - STAGE2_SHEET_MARGIN) - inst.aabb.max_y;
            let tf = RigidTransform::new(inst.tf.theta, inst.tf.tx, inst.tf.ty + shift_y);
            *inst = build_instance(prep, inst.spec_idx, inst.set_id, tf);
        }
    }

    if Instant::now() < deadline {
        if let Some((rep_insts, rep_sol)) = local_sparrow::repair_near_valid_layout(
            prep,
            &work,
            n_sets,
            Duration::from_millis(900),
            deadline,
        ) {
            return Some((rep_insts, rep_sol));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{Constraints, PieceSpec, Problem};

    fn rect_verts(w: f64, h: f64) -> Vec<Vec2> {
        vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(w, 0.0),
            Vec2::new(w, h),
            Vec2::new(0.0, h),
        ]
    }

    #[test]
    fn tight_fit_rect_w1500_and_circle_r750_import_cleanly() {
        let prob = Problem {
            length: 6000.0,
            width: 1500.0,
            pieces: vec![
                PieceSpec {
                    id: "rect_full_w".into(),
                    quantity: 1,
                    shape: Shape::Polygon {
                        vertices: rect_verts(500.0, 1500.0),
                    },
                },
                PieceSpec {
                    id: "circle_full_w".into(),
                    quantity: 1,
                    shape: Shape::Circle { radius: 750.0 },
                },
            ],
            constraints: Constraints::default(),
        };
        let prep = PreparedProblem::new(prob);
        let tol = adaptive_simplify_tol(&prep, 2);
        assert!((tol - 0.0005).abs() < 1e-6);
        let (sp_inst, spec_map) = build_sp_instance(&prep, &[1, 1], tol, &[]).expect("import ok");
        assert_eq!(spec_map, vec![0, 1]);
        assert_eq!(sp_inst.total_item_qty(), 2);
    }

    #[test]
    fn warm_start_roundtrip_preserves_transforms() {
        let prob = Problem {
            length: 2000.0,
            width: 1000.0,
            pieces: vec![PieceSpec {
                id: "box".into(),
                quantity: 2,
                shape: Shape::Polygon {
                    vertices: rect_verts(300.0, 200.0),
                },
            }],
            constraints: Constraints::default(),
        };
        let prep = PreparedProblem::new(prob);
        let (sp_inst, spec_map) = build_sp_instance(&prep, &[2], 0.0005, &[]).unwrap();
        let insts = vec![
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 10.0, 20.0)),
            build_instance(&prep, 0, 0, RigidTransform::new(0.5, 400.0, 300.0)),
        ];
        let ws = warm_start_solution(&sp_inst, &spec_map, &insts, 1000.0).unwrap();
        let back = export_instances_from_sp(&prep, &sp_inst, &ws, &spec_map, 0).unwrap();
        assert_eq!(back.len(), 2);
        for orig in &insts {
            let matched = back.iter().any(|b| {
                (b.tf.tx - orig.tf.tx).abs() < 0.05
                    && (b.tf.ty - orig.tf.ty).abs() < 0.05
                    && (b.tf.theta - orig.tf.theta).abs() < 1e-3
            });
            assert!(matched, "missing roundtrip match for {:?}", orig.tf);
        }
    }

    #[test]
    fn rescue_overhang_12mm_recovers_valid_solution() {
        let prob = Problem {
            length: 1000.0,
            width: 500.0,
            pieces: vec![PieceSpec {
                id: "block".into(),
                quantity: 2,
                shape: Shape::Polygon {
                    vertices: rect_verts(450.0, 400.0),
                },
            }],
            constraints: Constraints::default(),
        };
        let prep = PreparedProblem::new(prob);
        // Place piece 0 at x=40..490, piece 1 at x=562..1012 (12 mm overhang, plenty of room on left!)
        let insts = vec![
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 40.0, 20.0)),
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 562.0, 20.0)),
        ];
        assert!(layout_used_max_x(&insts) > 1011.0);
        let dl = Instant::now() + Duration::from_secs(3);
        let (rescued, sol) = rescue_and_verify(&prep, insts, 1, dl).expect("should rescue 12mm overhang");
        assert!(layout_used_max_x(&rescued) <= 1000.0);
        assert!(verify_solution(&prep.problem, &sol).valid);
    }

    #[test]
    fn polish_tail_simplex_f64_reduces_right_overhang() {
        let prob = Problem {
            length: 1000.0,
            width: 500.0,
            pieces: vec![PieceSpec {
                id: "block".into(),
                quantity: 2,
                shape: Shape::Polygon {
                    vertices: rect_verts(400.0, 400.0),
                },
            }],
            constraints: Constraints::default(),
        };
        let prep = PreparedProblem::new(prob);
        let mut insts = vec![
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 20.0, 20.0)),
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 615.0, 20.0)),
        ];
        let before = layout_used_max_x(&insts);
        let after = polish_tail_simplex_f64(
            &prep,
            &mut insts,
            350.0,
            Duration::from_millis(500),
            Instant::now() + Duration::from_secs(2),
        );
        assert!(after < before - 10.0, "expected tail simplex squeeze: before={before}, after={after}");
    }

    #[test]
    fn quota_mismatch_is_rejected() {
        let prob = Problem {
            length: 1000.0,
            width: 500.0,
            pieces: vec![
                PieceSpec {
                    id: "a".into(),
                    quantity: 1,
                    shape: Shape::Polygon {
                        vertices: rect_verts(100.0, 100.0),
                    },
                },
                PieceSpec {
                    id: "b".into(),
                    quantity: 1,
                    shape: Shape::Polygon {
                        vertices: rect_verts(100.0, 100.0),
                    },
                },
            ],
            constraints: Constraints::default(),
        };
        let prep = PreparedProblem::new(prob);
        // Two copies of spec 0, zero of spec 1 -> quota mismatch!
        let mut bad = vec![
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 10.0, 10.0)),
            build_instance(&prep, 0, 0, RigidTransform::new(0.0, 200.0, 10.0)),
        ];
        assert!(assign_canonical_quotas(&prep, &mut bad, 1).is_err());
    }

    #[test]
    fn strip_zones_blocks_defect_and_frozen_obstacles() {
        let mut prob = Problem {
            length: 1200.0,
            width: 600.0,
            pieces: vec![PieceSpec {
                id: "box".into(),
                quantity: 1,
                shape: Shape::Polygon {
                    vertices: rect_verts(200.0, 200.0),
                },
            }],
            constraints: Constraints::default(),
        };
        prob.constraints.defect_zones.push(vec![
            Vec2::new(100.0, 100.0),
            Vec2::new(300.0, 100.0),
            Vec2::new(300.0, 300.0),
            Vec2::new(100.0, 300.0),
        ]);
        let frozen = vec![vec![
            Vec2::new(0.0, 0.0),
            Vec2::new(80.0, 0.0),
            Vec2::new(80.0, 600.0),
            Vec2::new(0.0, 600.0),
        ]];
        let prep = PreparedProblem::new(prob);
        let (sp_inst, _) = build_sp_instance(&prep, &[1], 0.0005, &frozen).unwrap();
        assert_eq!(sp_inst.base_strip.zones.len(), 1);
        assert_eq!(sp_inst.base_strip.zones[0].shapes_cd().len(), 2);
        // Verify Container builds cleanly with quality-0 hazards from both defect and frozen obstacle
        let sp_prob = SPProblem::new(sp_inst).expect("SPProblem with zones should build");
        assert!(sp_prob.layout().container().quality_zones()[0].is_some());
    }

    #[test]
    fn combined_defect_zones_allowed_angles_and_flip_import_cleanly() {
        let mut prob = Problem {
            length: 1200.0,
            width: 600.0,
            pieces: vec![PieceSpec {
                id: "l_piece".into(),
                quantity: 1,
                shape: Shape::Polygon {
                    vertices: vec![
                        Vec2::new(0.0, 0.0),
                        Vec2::new(200.0, 0.0),
                        Vec2::new(200.0, 80.0),
                        Vec2::new(80.0, 80.0),
                        Vec2::new(80.0, 200.0),
                        Vec2::new(0.0, 200.0),
                    ],
                },
            }],
            constraints: Constraints {
                gap: 1.0,
                epsilon: 1e-4,
                rotation: RotationPolicy::AllowedAnglesRad(vec![0.0, std::f64::consts::FRAC_PI_2, PI]),
                allow_flip: true,
                defect_zones: vec![vec![
                    Vec2::new(400.0, 200.0),
                    Vec2::new(520.0, 200.0),
                    Vec2::new(520.0, 320.0),
                    Vec2::new(400.0, 320.0),
                ]],
            },
        };
        let prep = PreparedProblem::new(prob.clone());
        let (sp_inst, spec_map) = build_sp_instance(&prep, &[2], 0.0005, &[]).unwrap();
        assert_eq!(spec_map, vec![0]);
        assert_eq!(sp_inst.base_strip.zones.len(), 1);
        // Also ensure allow_flip=false + defect_zones builds cleanly
        prob.constraints.allow_flip = false;
        let prep_noflip = PreparedProblem::new(prob);
        let (sp_nf, _) = build_sp_instance(&prep_noflip, &[2], 0.0005, &[]).unwrap();
        assert_eq!(sp_nf.base_strip.zones.len(), 1);
    }
}
