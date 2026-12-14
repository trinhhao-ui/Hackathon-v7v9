#!/usr/bin/env python3
"""Task 1 (Spike S0): Benchmark upstream `sparrow` on representative fabric-nest instances.

Supports two modes:
  - FullSheet (for low75): pack N = (v11_n + 1) sets into strip_height = W + 2*s,
    check if strip_width <= L + 2*s, shift back by (-s, -s), and verify with `fabric-nest --verify-only`.
  - SuperBlock (for mid/pcs/dense): pack k sets (~60..110 pieces) into strip_height = W + 2*s,
    compute effective block density = (k * set_area) / ((strip_width - 2*s) * W) and compare with V11.2.
"""

import argparse
import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

SEP = 1.016


def circle_circumscribed_poly(radius: float, sides: int = 48):
    r_out = radius / math.cos(math.pi / sides)
    pts = []
    for i in range(sides):
        ang = 2.0 * math.pi * i / sides
        pts.append([r_out * math.cos(ang), r_out * math.sin(ang)])
    return pts


def build_sparrow_instance(prob: dict, n_sets: int, name: str, sep: float = SEP) -> dict:
    items = []
    for idx, p in enumerate(prob["pieces"]):
        if "vertices" in p and p["vertices"] is not None:
            pts = [[float(v[0]), float(v[1])] for v in p["vertices"]]
        else:
            pts = circle_circumscribed_poly(float(p["radius"]), 48)
        items.append({
            "id": idx,
            "demand": int(p["quantity"]) * n_sets,
            "orientation": {"rotation": {"mode": "continuous"}},
            "shape": {"type": "simple_polygon", "data": pts},
        })
    return {
        "name": name,
        "min_item_separation": sep,
        "items": items,
        "strip_height": float(prob["W"]) + 2.0 * sep,
    }


def export_to_fabric_solution(prob: dict, sp_output: dict, n_sets: int, sep: float = SEP) -> dict:
    placed = sp_output["solution"]["layout"]["placed_items"]
    counts = [0] * len(prob["pieces"])
    placements = []
    for item in placed:
        idx = int(item["item_id"])
        p = prob["pieces"][idx]
        qty = int(p["quantity"])
        set_id = counts[idx] // qty
        counts[idx] += 1
        tf = item["transformation"]
        reflected = bool(tf.get("reflected", False))
        rot_rad = math.radians(float(tf["rotation"]))
        tx, ty = float(tf["translation"][0]) - sep, float(tf["translation"][1]) - sep
        c, s = math.cos(rot_rad), math.sin(rot_rad)
        if "vertices" in p and p["vertices"] is not None:
            verts = []
            for vx, vy in p["vertices"]:
                y0 = -float(vy) if reflected else float(vy)
                x0 = float(vx)
                nx = c * x0 - s * y0 + tx
                ny = s * x0 + c * y0 + ty
                verts.append([nx, ny])
            placements.append({
                "set_id": set_id,
                "piece_id": p["id"],
                "vertices": verts,
            })
        else:
            placements.append({
                "set_id": set_id,
                "piece_id": p["id"],
                "center": [tx, ty],
            })
    return {"placements": placements}


def run_sparrow_once(
    sparrow_bin: Path,
    prob: dict,
    n_sets: int,
    name: str,
    time_sec: int,
    workers: int,
    seed: int,
    work_dir: Path,
):
    inst = build_sparrow_instance(prob, n_sets, name)
    in_path = work_dir / f"{name}.json"
    in_path.write_text(json.dumps(inst), encoding="utf-8")
    cmd = [
        str(sparrow_bin),
        "-i", str(in_path),
        "-t", str(time_sec),
        "-s", str(seed),
        "--workers", str(workers),
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(work_dir), capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    out_json = work_dir / "output" / f"final_{name}.json"
    if proc.returncode != 0 or not out_json.exists():
        return None, elapsed, f"rc={proc.returncode} err={proc.stderr[-200:]}"
    data = json.loads(out_json.read_text(encoding="utf-8"))
    return data, elapsed, ""


def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--sparrow-bin", type=Path, required=True)
    ap.add_argument("--fabric-bin", type=Path, default=root / "fabric-nest/target/release/fabric-nest.exe")
    ap.add_argument("--time-limit", type=int, default=30)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--v11-csv", type=Path, required=True)
    ap.add_argument("--out-md", type=Path, default=root / "tasks/v12_spike.md")
    args = ap.parse_args()

    oracle = {}
    with (root / "tools/oracle_baseline.csv").open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            oracle[r["file"]] = r

    v11_rows = []
    with args.v11_csv.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v11_rows.append(r)

    full_results = []
    block_results = []

    with tempfile.TemporaryDirectory() as tmp:
        work_dir = Path(tmp)
        for r in v11_rows:
            fn = r["file"]
            b = oracle[fn]
            strat = b["strat"]
            v11_n = int(r["n"])
            v11_util = float(r["utilization"])
            pcs_per_set = int(b["pieces_per_set"])
            set_area = float(b["set_area"])
            prob_path = root / "train" / fn
            prob = json.loads(prob_path.read_text(encoding="utf-8"))
            L, W = float(prob["L"]), float(prob["W"])

            if strat == "low75":
                target_n = v11_n + 1
                name = f"full_{fn[:-5]}_n{target_n}"
                sp_out, elapsed, err = run_sparrow_once(
                    args.sparrow_bin, prob, target_n, name, args.time_limit, args.workers, args.seed, work_dir
                )
                if sp_out is None:
                    full_results.append((fn, v11_n, target_n, None, False, elapsed, err))
                    print(f"[FullSheet] {fn}: ERROR {err}", flush=True)
                    continue
                sw = float(sp_out["solution"]["strip_width"])
                eff_len = sw - 2.0 * SEP
                fits = eff_len <= L + 1e-6
                verified = False
                ver_msg = ""
                if fits:
                    sol = export_to_fabric_solution(prob, sp_out, target_n)
                    sol_path = work_dir / f"sol_{name}.json"
                    sol_path.write_text(json.dumps(sol), encoding="utf-8")
                    vp = subprocess.run(
                        [str(args.fabric_bin), "--verify-only", str(prob_path), str(sol_path)],
                        capture_output=True, text=True,
                    )
                    verified = vp.returncode == 0
                    ver_msg = (vp.stdout or vp.stderr).strip().splitlines()[-1] if (vp.stdout or vp.stderr) else ""
                full_results.append((fn, v11_n, target_n, eff_len, verified, elapsed, ver_msg))
                print(
                    f"[FullSheet] {fn}: v11_n={v11_n} -> target={target_n} | eff_L={eff_len:.1f}/{L:.0f} "
                    f"| fits={fits} | verified={verified} | {elapsed:.1f}s",
                    flush=True,
                )
            else:
                # Choose k so 60 <= k * pcs_per_set <= 110
                k = max(2, min(v11_n, round(85.0 / max(1, pcs_per_set))))
                while k * pcs_per_set < 60 and k < v11_n:
                    k += 1
                while k * pcs_per_set > 110 and k > 2:
                    k -= 1
                name = f"blk_{fn[:-5]}_k{k}"
                sp_out, elapsed, err = run_sparrow_once(
                    args.sparrow_bin, prob, k, name, args.time_limit, args.workers, args.seed, work_dir
                )
                if sp_out is None:
                    block_results.append((fn, strat, v11_n, k, None, v11_util, None, elapsed, err))
                    print(f"[SuperBlock] {fn}: ERROR {err}", flush=True)
                    continue
                sw = float(sp_out["solution"]["strip_width"])
                eff_len = sw - 2.0 * SEP
                blk_density = (k * set_area) / (eff_len * W)
                delta_pct = (blk_density - v11_util) * 100.0
                block_results.append((fn, strat, v11_n, k, eff_len, v11_util, blk_density, elapsed, f"{delta_pct:+.2f}%"))
                print(
                    f"[SuperBlock] {fn} ({strat}): k={k} ({k*pcs_per_set} pcs) | blk_dens={blk_density*100:.2f}% "
                    f"vs v11={v11_util*100:.2f}% ({delta_pct:+.2f}%) | {elapsed:.1f}s",
                    flush=True,
                )

    wins_full = sum(1 for x in full_results if x[4])
    wins_blk = sum(1 for x in block_results if x[6] is not None and (x[6] - x[5]) >= 0.025)
    lines = [
        f"# V12 Spike S0 — Upstream `sparrow` (6186a79) @ {args.time_limit}s, {args.workers} workers",
        "",
        f"- **FullSheet (`low75`)**: {wins_full}/{len(full_results)} verified wins at `n_V11 + 1`",
        f"- **SuperBlock (other strata)**: {wins_blk}/{len(block_results)} blocks exceeding V11.2 density by `>= +2.5%`",
        "",
        "## FullSheet Results (`low75`)",
        "",
        "| File | V11.2 n | Target n | eff_L (mm) | Verified | Time (s) | Note |",
        "|---|---:|---:|---:|:---:|---:|---|",
    ]
    for fn, v11_n, tn, eff_l, ver, el, msg in full_results:
        el_s = f"{eff_l:.1f}" if eff_l is not None else "ERR"
        lines.append(f"| `{fn}` | {v11_n} | {tn} | {el_s} | {'PASS' if ver else 'FAIL'} | {el:.1f} | {msg[:80]} |")
    lines += [
        "",
        "## SuperBlock Results (`mid75_80` / `mid80_85` / `pcs650` / `dense85`)",
        "",
        "| File | Stratum | V11.2 n | k (sets) | Block L (mm) | V11.2 util | Block dens | Delta | Time (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for fn, st, v11_n, k, eff_l, u11, bd, el, dstr in block_results:
        el_s = f"{eff_l:.1f}" if eff_l is not None else "ERR"
        bd_s = f"{bd*100:.2f}%" if bd is not None else "ERR"
        lines.append(f"| `{fn}` | `{st}` | {v11_n} | {k} | {el_s} | {u11*100:.2f}% | {bd_s} | {dstr} | {el:.1f} |")

    args.out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote {args.out_md}", flush=True)


if __name__ == "__main__":
    main()
