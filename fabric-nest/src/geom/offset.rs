use std::f64::consts::PI;

use crate::geom::distance::point_segment_dist_sq;
use crate::geom::{polygon_area, Vec2};
use crate::model::{Problem, Shape};

/// Monotone chain CCW convex hull in O(V log V).
pub fn convex_hull(pts: &[Vec2]) -> Vec<Vec2> {
    let mut sorted: Vec<Vec2> = pts.to_vec();
    sorted.sort_by(|a, b| {
        a.x.partial_cmp(&b.x)
            .unwrap()
            .then_with(|| a.y.partial_cmp(&b.y).unwrap())
    });
    sorted.dedup_by(|a, b| a.dist_sq(*b) <= 1e-18);
    if sorted.len() <= 2 {
        return sorted;
    }

    let mut lower: Vec<Vec2> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 {
            let a = lower[lower.len() - 2];
            let b = lower[lower.len() - 1];
            if (b - a).cross(p - a) <= 1e-10 {
                lower.pop();
            } else {
                break;
            }
        }
        lower.push(p);
    }

    let mut upper: Vec<Vec2> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 {
            let a = upper[upper.len() - 2];
            let b = upper[upper.len() - 1];
            if (b - a).cross(p - a) <= 1e-10 {
                upper.pop();
            } else {
                break;
            }
        }
        upper.push(p);
    }

    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Guaranteed lower bound on the Minkowski dilation area A(P (+) B(0, r)):
/// - Exact for circles: pi * (R + r)^2
/// - Exact for convex polygons: A(P) + r * Perim(P) + pi * r^2
/// - Guaranteed safe lower bound for ANY concave polygon (even with 0.056 mm edges or 0.35 mm narrow slits):
///   A(P) + r * sum_{e in dP cap dConv(P)} |e| + pi * r^2
///   (via orthogonal metric-projection decomposition outside Conv(P), never overestimates!).
pub fn safe_minkowski_lower_area(shape: &Shape, r: f64) -> f64 {
    let r = r.max(0.0);
    match shape {
        Shape::Circle { radius } => PI * (radius + r) * (radius + r),
        Shape::Polygon { vertices } => {
            let base = polygon_area(vertices);
            if r == 0.0 || vertices.len() < 3 {
                return base;
            }
            let hull = convex_hull(vertices);
            if hull.len() < 3 {
                return base;
            }
            let mut outer_len = 0.0;
            let nh = hull.len();
            let nv = vertices.len();

            for i in 0..nv {
                let p0 = vertices[i];
                let p1 = vertices[(i + 1) % nv];
                let edge_vec = p1 - p0;
                let len = edge_vec.norm();
                if len <= 1e-12 {
                    continue;
                }
                for k in 0..nh {
                    let h0 = hull[k];
                    let h1 = hull[(k + 1) % nh];
                    if point_segment_dist_sq(p0, h0, h1) <= 1e-12
                        && point_segment_dist_sq(p1, h0, h1) <= 1e-12
                        && edge_vec.dot(h1 - h0) > 0.0
                    {
                        outer_len += len;
                        break;
                    }
                }
            }
            base + r * outer_len + PI * r * r
        }
    }
}

/// Mathematically strict upper bound on achievable complete sets `n`.
/// Also returns 0 if any single piece cannot fit inside [0, L] x [0, W] under any rotation.
pub fn strict_upper_bound_n(problem: &Problem) -> usize {
    if !all_single_pieces_fit_sheet(problem) {
        return 0;
    }
    let r = 0.5 * (problem.constraints.gap - problem.constraints.epsilon).max(0.0);
    let dilated_set_area: f64 = problem
        .pieces
        .iter()
        .map(|p| safe_minkowski_lower_area(&p.shape, r) * (p.quantity as f64))
        .sum();
    if dilated_set_area <= 0.0 {
        return 0;
    }
    let dilated_sheet = (problem.length + 1.0) * (problem.width + 1.0);
    let area_ub = (dilated_sheet / dilated_set_area).floor() as usize;
    area_ub.min(compute_geometric_upper_bound(problem, area_ub))
}

/// Task 7a: Mathematically strict geometric upper bound combining:
/// 1. Exact circle-in-strip pitch theorem: for any circle of radius `R` where
///    `2*R + g_eff > W - 2*R`, consecutive circle centers in `[R, W - R]` must satisfy
///    `|x_i - x_j| >= sqrt((2*R + g_eff)^2 - (W - 2*R)^2)`, yielding an airtight upper bound
///    on the total number of copies of that circle (and therefore on `n = floor(max_copies / qty)`).
/// 2. Rotating-calipers minimum width `min_caliper_width` check (`w_min > W + 2*eps => n = 0`).
pub fn compute_geometric_upper_bound(problem: &Problem, area_ub: usize) -> usize {
    let mut ub = area_ub;
    let l = problem.length;
    let w = problem.width;
    let eps = problem.constraints.epsilon;
    let g_eff = (problem.constraints.gap - eps).max(0.0);

    for spec in &problem.pieces {
        if spec.quantity == 0 {
            continue;
        }
        match &spec.shape {
            Shape::Circle { radius } => {
                let r = *radius;
                let diam = 2.0 * r;
                if diam > w + 2.0 * eps || diam > l + 2.0 * eps {
                    return 0;
                }
                let max_dy = (w + 2.0 * eps - diam).max(0.0);
                let min_dist = diam + g_eff;
                if min_dist > max_dy + 1e-9 {
                    let dx = (min_dist * min_dist - max_dy * max_dy).sqrt();
                    if dx > 1e-9 {
                        let usable_l = (l + 2.0 * eps - diam).max(0.0);
                        let max_copies = 1 + ((usable_l / dx) + 1e-9).floor() as usize;
                        ub = ub.min(max_copies / spec.quantity);
                    }
                }
            }
            Shape::Polygon { vertices } => {
                let hull = convex_hull(vertices);
                let w_min = min_caliper_width(&hull);
                if w_min > w.max(l) + 2.0 * eps {
                    return 0;
                }
            }
        }
    }
    ub
}

/// Exact minimum caliper width of a convex hull (O(H^2) for small hulls, exact across all hull edges).
pub fn min_caliper_width(hull: &[Vec2]) -> f64 {
    let m = hull.len();
    if m < 3 {
        return 0.0;
    }
    let mut best = f64::INFINITY;
    for i in 0..m {
        let a = hull[i];
        let b = hull[(i + 1) % m];
        let e = b - a;
        let len = e.norm();
        if len <= 1e-12 {
            continue;
        }
        let nx = -e.y / len;
        let ny = e.x / len;
        let mut max_d = 0.0_f64;
        for &p in hull {
            let d = ((p.x - a.x) * nx + (p.y - a.y) * ny).abs();
            if d > max_d {
                max_d = d;
            }
        }
        if max_d < best {
            best = max_d;
        }
    }
    if best.is_finite() { best } else { 0.0 }
}

/// Fast single-piece feasibility test for n = 0 detection in < 1 ms:
/// checks minimum bounding rectangle across hull edge orientations, exact sheet-diagonal
/// orientations, fine angle sweep, and 1D golden-section refinement around the tightest angle.
pub fn piece_fits_sheet(shape: &Shape, length: f64, width: f64, eps: f64) -> bool {
    let l_max = length + 2.0 * eps;
    let w_max = width + 2.0 * eps;
    match shape {
        Shape::Circle { radius } => {
            let d = 2.0 * radius;
            d <= l_max && d <= w_max
        }
        Shape::Polygon { vertices } => {
            let hull = convex_hull(vertices);
            if hull.is_empty() {
                return true;
            }
            // Negative or zero means the rotated hull fits inside l_max x w_max (or w_max x l_max).
            let excess_at = |theta: f64| -> f64 {
                let (s, c) = theta.sin_cos();
                let mut min_x = f64::INFINITY;
                let mut max_x = f64::NEG_INFINITY;
                let mut min_y = f64::INFINITY;
                let mut max_y = f64::NEG_INFINITY;
                for &p in &hull {
                    let rx = c * p.x - s * p.y;
                    let ry = s * p.x + c * p.y;
                    min_x = min_x.min(rx);
                    max_x = max_x.max(rx);
                    min_y = min_y.min(ry);
                    max_y = max_y.max(ry);
                }
                let dx = max_x - min_x;
                let dy = max_y - min_y;
                ((dx - l_max).max(dy - w_max)).min((dy - l_max).max(dx - w_max))
            };

            // 1. All hull edge orientations + sheet-diagonal offsets from each hull edge
            let diag1 = w_max.atan2(l_max);
            let diag2 = l_max.atan2(w_max);
            for i in 0..hull.len() {
                let e = hull[(i + 1) % hull.len()] - hull[i];
                let base = -e.y.atan2(e.x);
                for ang in [base, base + diag1, base - diag1, base + diag2, base - diag2] {
                    if excess_at(ang) <= 0.0 {
                        return true;
                    }
                }
            }

            // 2. Hull diameter chord + sheet-diagonal offsets (catches ultra-thin diagonal beams)
            let mut best_d2 = 0.0_f64;
            let mut diam_vec = hull[0];
            let m = hull.len();
            if m >= 2 {
                let step = (m / 64).max(1);
                for i in (0..m).step_by(step) {
                    for j in ((i + 1)..m).step_by(step) {
                        let v = hull[j] - hull[i];
                        let d2 = v.norm_sq();
                        if d2 > best_d2 {
                            best_d2 = d2;
                            diam_vec = v;
                        }
                    }
                }
                let d_base = -diam_vec.y.atan2(diam_vec.x);
                for ang in [d_base + diag1, d_base - diag1, d_base + diag2, d_base - diag2] {
                    if excess_at(ang) <= 0.0 {
                        return true;
                    }
                }
            }

            // 3. Fine sweep over [0, pi/2] + 1D golden-section refinement around best bracket
            let steps = 720usize;
            let dt = std::f64::consts::FRAC_PI_2 / (steps as f64);
            let mut best_ang = 0.0_f64;
            let mut best_exc = f64::INFINITY;
            for s in 0..=steps {
                let ang = dt * (s as f64);
                let exc = excess_at(ang);
                if exc <= 0.0 {
                    return true;
                }
                if exc < best_exc {
                    best_exc = exc;
                    best_ang = ang;
                }
            }

            // Golden-section search inside [best_ang - 2*dt, best_ang + 2*dt] for < 1e-7 rad windows
            let inv_phi = 0.618_033_988_749_894_9_f64;
            let mut a = best_ang - 2.0 * dt;
            let mut b = best_ang + 2.0 * dt;
            let mut c = b - (b - a) * inv_phi;
            let mut d = a + (b - a) * inv_phi;
            let mut fc = excess_at(c);
            let mut fd = excess_at(d);
            if fc <= 0.0 || fd <= 0.0 {
                return true;
            }
            for _ in 0..32 {
                if fc < fd {
                    b = d;
                    d = c;
                    fd = fc;
                    c = b - (b - a) * inv_phi;
                    fc = excess_at(c);
                    if fc <= 0.0 {
                        return true;
                    }
                } else {
                    a = c;
                    c = d;
                    fc = fd;
                    d = a + (b - a) * inv_phi;
                    fd = excess_at(d);
                    if fd <= 0.0 {
                        return true;
                    }
                }
            }
            excess_at(0.5 * (a + b)) <= 0.0
        }
    }
}

pub fn all_single_pieces_fit_sheet(problem: &Problem) -> bool {
    problem.pieces.iter().all(|p| {
        piece_fits_sheet(
            &p.shape,
            problem.length,
            problem.width,
            problem.constraints.epsilon,
        )
    })
}

/// Builds a simplified convex outer surrogate polygon with <= `max_vertices` (e.g. 24)
/// guaranteed to enclose every vertex and edge of `pts` with distance >= `margin` (e.g. 0.5005 mm).
/// Used as Level-3 fast safe-accept filter for polygons with > 28 vertices.
pub fn build_outer_surrogate(pts: &[Vec2], margin: f64, max_vertices: usize) -> Vec<Vec2> {
    let k = max_vertices.max(6);
    let hull = convex_hull(pts);
    let safety = margin + 1e-3; // e.g. 0.5015 mm > 0.5005 mm

    // Collect <= k outward unit normals: if hull has <= k edges, use exact hull edge normals;
    // otherwise use k uniformly spaced support directions so half-planes are well-conditioned and <= k vertices.
    let normals: Vec<Vec2> = if hull.len() >= 3 && hull.len() <= k {
        let mut ns = Vec::with_capacity(hull.len());
        for i in 0..hull.len() {
            let e = hull[(i + 1) % hull.len()] - hull[i];
            let len = e.norm();
            if len > 1e-12 {
                ns.push(Vec2::new(e.y / len, -e.x / len));
            }
        }
        if ns.len() >= 3 {
            ns
        } else {
            uniform_normals(k)
        }
    } else {
        uniform_normals(k)
    };

    // Each half-plane: n_i . x <= max_{p in hull} (n_i . p) + safety
    let m = normals.len();
    let offsets: Vec<f64> = normals
        .iter()
        .map(|&n| {
            let sup = hull
                .iter()
                .map(|p| p.dot(n))
                .fold(f64::NEG_INFINITY, f64::max);
            sup + safety
        })
        .collect();

    // If two adjacent normals in `hull` are nearly parallel (small exterior turn angle),
    // insert bisector normal or clamp — wait: if hull had <= k edges, sharp acute turns could shoot far,
    // whereas intersecting consecutive half-planes of uniform k-DOP (or merging near-collinear normals) is bounded.
    // Filter out consecutive near-parallel normals (< 1e-4 rad) before intersecting:
    let mut filt_n: Vec<Vec2> = Vec::with_capacity(m);
    let mut filt_c: Vec<f64> = Vec::with_capacity(m);
    for i in 0..m {
        if let Some(&prev_n) = filt_n.last() {
            if prev_n.cross(normals[i]) <= 1e-4 {
                continue;
            }
        }
        filt_n.push(normals[i]);
        filt_c.push(offsets[i]);
    }
    if filt_n.len() >= 2 && filt_n[filt_n.len() - 1].cross(filt_n[0]) <= 1e-4 {
        filt_n.pop();
        filt_c.pop();
    }
    if filt_n.len() < 3 {
        return build_uniform_kdop(&hull, safety, k);
    }

    // Check if any consecutive pair has turn angle >= pi - 0.05 (which cannot happen on uniform k-DOP,
    // only on a very thin 2-edge degenerate hull); fallback to uniform k-DOP if so.
    let mf = filt_n.len();
    let mut out = Vec::with_capacity(mf);
    for i in 0..mf {
        let n1 = filt_n[i];
        let c1 = filt_c[i];
        let n2 = filt_n[(i + 1) % mf];
        let c2 = filt_c[(i + 1) % mf];
        let det = n1.cross(n2);
        if det <= 0.05 {
            return build_uniform_kdop(&hull, safety, k);
        }
        let x = (c1 * n2.y - c2 * n1.y) / det;
        let y = (n1.x * c2 - n2.x * c1) / det;
        out.push(Vec2::new(x, y));
    }
    out
}

fn uniform_normals(k: usize) -> Vec<Vec2> {
    (0..k)
        .map(|i| {
            let ang = 2.0 * PI * (i as f64) / (k as f64);
            Vec2::new(ang.cos(), ang.sin())
        })
        .collect()
}

fn build_uniform_kdop(hull: &[Vec2], safety: f64, k: usize) -> Vec<Vec2> {
    let normals = uniform_normals(k);
    let offsets: Vec<f64> = normals
        .iter()
        .map(|&n| {
            hull.iter()
                .map(|p| p.dot(n))
                .fold(f64::NEG_INFINITY, f64::max)
                + safety
        })
        .collect();
    let mut out = Vec::with_capacity(k);
    for i in 0..k {
        let n1 = normals[i];
        let c1 = offsets[i];
        let n2 = normals[(i + 1) % k];
        let c2 = offsets[(i + 1) % k];
        let det = n1.cross(n2);
        let x = (c1 * n2.y - c2 * n1.y) / det;
        let y = (n1.x * c2 - n2.x * c1) / det;
        out.push(Vec2::new(x, y));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::geom::distance::{point_in_polygon, point_to_polygon_boundary_dist};
    use crate::io::read_problem;
    use std::fs;
    use std::path::PathBuf;

    #[test]
    fn minkowski_bound_matches_circle_and_convex_and_never_overestimates_narrow_concave_slits() {
        let r = 0.4999995;
        // Circle exact
        let c = Shape::Circle { radius: 50.0 };
        assert!((safe_minkowski_lower_area(&c, r) - PI * (50.0 + r).powi(2)).abs() < 1e-9);

        // Convex rectangle exact Steiner
        let rect = Shape::Polygon {
            vertices: vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(100.0, 0.0),
                Vec2::new(100.0, 50.0),
                Vec2::new(0.0, 50.0),
            ],
        };
        let steiner = 5000.0 + r * 300.0 + PI * r * r;
        assert!((safe_minkowski_lower_area(&rect, r) - steiner).abs() < 1e-8);

        // Concave U-slit with ultra-narrow 0.1 mm slit (< 2r = 1 mm!):
        // Outer box 100x100, slit width 0.1 mm, depth 90 mm -> true dilation fills the entire 0.1x90 slit!
        // True dilated area is strictly <= outer box dilated area: 100*100 + 400*r + pi*r^2.
        // Naive Steiner would wrongly add 2*90*r = 90 mm^2 and OVERESTIMATE!
        let narrow_u = Shape::Polygon {
            vertices: vec![
                Vec2::new(0.0, 0.0),
                Vec2::new(100.0, 0.0),
                Vec2::new(100.0, 100.0),
                Vec2::new(50.05, 100.0),
                Vec2::new(50.05, 10.0),
                Vec2::new(49.95, 10.0),
                Vec2::new(49.95, 100.0),
                Vec2::new(0.0, 100.0),
            ],
        };
        let safe_area = safe_minkowski_lower_area(&narrow_u, r);
        let true_upper = 100.0 * 100.0 + 400.0 * r + PI * r * r;
        assert!(
            safe_area <= true_upper,
            "safe_area {safe_area} overestimated true dilated area <= {true_upper}!"
        );
        assert!(safe_area > polygon_area(match &narrow_u { Shape::Polygon { vertices } => vertices, _ => unreachable!() }));
    }

    #[test]
    fn outer_surrogate_encloses_all_train_and_stress_polygons_with_0p5005_margin() {
        let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .unwrap()
            .to_path_buf();
        for dir_name in ["train", "stress_tests"] {
            let dir = root.join(dir_name);
            if !dir.exists() {
                continue;
            }
            for entry in fs::read_dir(dir).unwrap().flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                let prob = read_problem(&p).unwrap();
                let n_strict = strict_upper_bound_n(&prob);
                let area_bound = ((prob.length + 1.0) * (prob.width + 1.0) / prob.set_area()).floor() as usize;
                assert!(n_strict <= area_bound);

                for spec in &prob.pieces {
                    if let Shape::Polygon { vertices } = &spec.shape {
                        if vertices.len() > 28 {
                            let outer = build_outer_surrogate(vertices, 0.5005, 24);
                            assert!(outer.len() <= 24);
                            for &v in vertices {
                                assert!(
                                    point_in_polygon(v, &outer),
                                    "{} {}: vertex {:?} outside outer surrogate",
                                    p.display(),
                                    spec.id,
                                    v
                                );
                                let d = point_to_polygon_boundary_dist(v, &outer);
                                assert!(
                                    d >= 0.5005 - 1e-6,
                                    "{} {}: margin {:.6} < 0.5005",
                                    p.display(),
                                    spec.id,
                                    d
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn piece_fits_sheet_catches_sub_quarter_degree_diagonal_beam() {
        // 6178 x 8 mm beam rotated arbitrarily at 31.7 deg: feasible angle window inside 6000 x 1500 is < 0.08 deg!
        let ang = 31.7_f64.to_radians();
        let (s, c) = ang.sin_cos();
        let rot = |x: f64, y: f64| Vec2::new(c * x - s * y, s * x + c * y);
        let tight_beam = Shape::Polygon {
            vertices: vec![
                rot(0.0, 0.0),
                rot(6178.0, 0.0),
                rot(6178.0, 8.0),
                rot(0.0, 8.0),
            ],
        };
        assert!(piece_fits_sheet(&tight_beam, 6000.0, 1500.0, 1e-6));

        // 6186 x 8 mm exceeds diagonal hypot(6000, 1500) = 6184.658 mm -> impossible
        let too_long = Shape::Polygon {
            vertices: vec![
                rot(0.0, 0.0),
                rot(6186.0, 0.0),
                rot(6186.0, 8.0),
                rot(0.0, 8.0),
            ],
        };
        assert!(!piece_fits_sheet(&too_long, 6000.0, 1500.0, 1e-6));
    }

    #[test]
    fn geometric_upper_bound_zero_exceptions_across_all_datasets() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
        let baseline_path = root.join("tools").join("oracle_baseline.csv");
        let mut oracle_map = std::collections::HashMap::new();
        if let Ok(csv_text) = std::fs::read_to_string(&baseline_path) {
            for line in csv_text.lines().skip(1) {
                let cols: Vec<&str> = line.split(',').collect();
                if cols.len() >= 8 {
                    if let Ok(on) = cols[7].parse::<usize>() {
                        oracle_map.insert(cols[0].to_string(), on);
                    }
                }
            }
        }
        let mut checked = 0usize;
        for dir_name in ["train", "holdout", "stress_tests", "adversarial_tests"] {
            let dir = root.join(dir_name);
            if !dir.is_dir() {
                continue;
            }
            for entry in std::fs::read_dir(&dir).unwrap().flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) != Some("json") {
                    continue;
                }
                let prob = crate::io::read_problem(&p).unwrap();
                let ub = strict_upper_bound_n(&prob);
                if let Some(fname) = p.file_name().and_then(|s| s.to_str()) {
                    if let Some(&oracle_n) = oracle_map.get(fname) {
                        assert!(
                            ub >= oracle_n,
                            "Task 7a violation on {fname}: strict_upper_bound_n={ub} < oracle_n={oracle_n}"
                        );
                    }
                }
                checked += 1;
            }
        }
        assert!(checked >= 1000, "expected >= 1000 dataset files checked, got {checked}");
    }
}
