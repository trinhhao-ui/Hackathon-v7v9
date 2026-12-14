# V12 Results — Superset × SOTA Fusion (`feat/v12-superset-sota`)

## 1. Spike S0 (`tasks/v12_spike.md`)
- **Gate S0 = GO:** 5/5 SuperBlocks exceeded V11.2 density by **`+3.34%` to `+7.38%`** (`set_000147`: `+7.38%`, `set_000387`: `+6.20%`, `set_000584`: `+5.43%`, `set_000781`: `+5.23%`, `set_000694`: `+3.34%`).

## 2. Iterative 30s Breakthrough Progression (`bench_rep30`, 10 representative datasets across all 5 strata, `--time-limit 30 --threads 12 --seed 42`)

Baseline reference: `V11ci` (105s CI reference = **214** sets), `Oracle` = **219** sets.

| Iteration | Key Hypothesis / Change | Total `n` | `dV11ci` | W / T / L | `dOrac` | Max Time | Valid | Decision |
|---|---|---:|---:|---:|---:|---:|:---:|---|
| `V12-iter0` | Initial V12 bridge + SOTA after Stage 1 | 212 | `-2` | 0 / 8 / 2 | `-7` | 30.8s | 10/10 | Baseline |
| `V12-iter1` | Non-blocking `TargetSheetListener`, adaptive 3x fast-descent shrink in `explore.rs`, rigid block-to-block binary-search slide, `8/4` thread split | 214 | `+0` | 2 / 6 / 2 | `-5` | 30.6s | 10/10 | Keep (`+2`) |
| `V12-iter2` | Early-Launch SOTA (`t = 0.05s` SuperBlock, `t = 3.5s` FullSheet) | 215 | `+1` | 2 / 6 / 2 | `-4` | 30.5s | 10/10 | Keep (`+1`, `000584`: 26→28) |
| `V12-iter3` | Force `k >= 3` (75..110 pcs) | 211 | `-3` | 0 / 8 / 2 | `-8` | 30.9s | 10/10 | **Revert** (tiny `k=2` converges 3x faster at 15s) |
| `V12-iter4` | Dual-k parallel (`2+2` threads) + `GLOBAL_BEST_N` live sync | 214 | `+0` | 2 / 6 / 2 | `-5` | 31.3s | 10/10 | **Revert Dual-k** (halving threads hurt density `-2..3%`) |
| `V12-iter5` | Single-k full threads + `GLOBAL_BEST_N` + fast 140ms tail rescue + strict `<= 30.0s` Hard Gate | **216** | **`+2`** | **2 / 7 / 1** | **`-3`** | **29.8s** | **10/10** | **Checkpoint Commit** |
| `V12-iter6` | 6 SOTA threads on `low75` (`<= 260` pcs) + remove double `sota_deadline` margin (`500ms`) | **216** | **`+2`** | **2 / 7 / 1** | **`-3`** | **29.1s** | **10/10** | **Keep** (`000270`: 10→11, `000122`: `-251mm`, `<= 29.1s`) |
| `V12-iter7` | 6 SOTA threads for all strata | **216** | **`+2`** | **2 / 8 / 0** | **`-3`** | 30.1s | 10/10 | `000387`: **14→15 (+1 over Oracle!)**, `000147`: 26, **0 losses**; `000584` hit 6028mm → motivated Tail-Squeeze |
| `V12-iter9` | `blk_secs` share `0.52 → 0.60` + 6 SOTA threads | 212 | `-2` | 1 / 6 / 3 | `-7` | 29.1s | 10/10 | **Revert** (starved V11 & TailWindow); keep `iter6` + Tail-Squeeze + `stage1c` guard |

### Key Per-Test Breakthrough Highlights (30s vs 105s `V11ci`)
- `set_000584.json` (`mid80_85`): `26 → 28` (**`+2` sets**, `83.48%` util, matches Oracle in 30s)
- `set_000781.json` (`dense85`): `25 → 26` (**`+1` set**, `85.12%` util, matches Oracle in 30s)
- `set_000387.json` (`mid75_80`): `14 → 15` (**`+1` set over Oracle**, `80.92%` util in `iter7`)
- `set_000270.json` (`low75`): `10 → 11` (`80.90%` util, `eff_L = 5998.9 mm`, rescued cleanly in 28.8s)
- `set_000020.json` (`pcs650`): `34` verified (`n = 35` reached `6016.0 mm`, only 16 mm from beating Oracle)

## 3. Hard Gates & Anti-Overfit Verification

| Gate | Command / Suite | Result | Details |
|---|---|---|---|
| **Offline Build (`-D warnings`)** | `cargo test --release --locked --offline` (`-D warnings`) | **0 warnings** | Offline vendored `sparrow` + `jagua-rs` + `mimalloc`, `Dockerfile` synced |
| **V12 Unit Tests** | `sota_bridge` (7), `sota_workers` (3), `thread_budget` (1), `policy` (1), `main` (4) | **16/16 PASS** | Includes tight-fit `W=1500`/`R=750`, warm-start, 12mm rescue, tail simplex, rigid block slide, jagged frontier, `--mode min-length` |
| **Task 7a (`n_max_geom`)** | `geometric_upper_bound_zero_exceptions_across_all_datasets` | **PASS (0 exceptions)** | Checked across `1,222` files (`1,000 train + 150 holdout + 52 stress + 20 adversarial`) |
| **Task 7c (PGO Build)** | `tools/build_pgo.ps1` (`llvm-profdata merge` + `profile-use`) | **PASS** | 24 `.profraw` merged cleanly, PGO binary compiled cleanly |
| **Task 8 (`policy.rs`)** | `tools/fit_policy.py` (5-Fold CV on `1,000 train/` only, 0% holdout leakage) | **PASS (91.32% CV)** | Generated `fabric-nest/src/solver/policy.rs` |
| **20/20 `adversarial_tests/`** | `tools/benchmark.py --time-limit 4 --threads 12` | **20/20 VALID** | `total_n = 72,292`, `max_time = 5.99s <= 9s`, `max_mem = 1,667 MB < 2 GB` |
| **52/52 `stress_tests/`** | `tools/benchmark.py --time-limit 3 --threads 12` | **52/52 VALID** | `total_n = 1,627`, `avg_time = 2.74s`, `max_mem = 232 MB` |
| **Anti-Overfit `holdout/` (10 unseen)** | `tools/benchmark.py --time-limit 30 --threads 12 --limit 10` | **10/10 VALID** | `total_n = 181`, `avg_util = 78.68%` (up to `83.14%`), `max_time = 29.07s <= 30.0s`, `max_mem = 109 MB` |
