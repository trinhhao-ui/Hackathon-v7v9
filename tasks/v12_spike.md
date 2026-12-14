# V12 Spike S0 — Upstream `sparrow` (6186a79) @ 30s, 6 workers

- **FullSheet (`low75`)**: 0/5 verified wins at `n_V11 + 1`
- **SuperBlock (other strata)**: 5/5 blocks exceeding V11.2 density by `>= +2.5%`

## FullSheet Results (`low75`)

| File | V11.2 n | Target n | eff_L (mm) | Verified | Time (s) | Note |
|---|---:|---:|---:|:---:|---:|---|
| `set_000122.json` | 6 | 7 | 6224.4 | FAIL | 30.8 |  |
| `set_000270.json` | 10 | 11 | 6013.2 | FAIL | 31.1 |  |
| `set_000536.json` | 5 | 6 | 6535.9 | FAIL | 32.1 |  |
| `set_000598.json` | 6 | 7 | 6168.2 | FAIL | 31.6 |  |
| `set_000659.json` | 5 | 6 | 6071.8 | FAIL | 30.8 |  |

## SuperBlock Results (`mid75_80` / `mid80_85` / `pcs650` / `dense85`)

| File | Stratum | V11.2 n | k (sets) | Block L (mm) | V11.2 util | Block dens | Delta | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `set_000147.json` | `pcs650` | 24 | 3 | 682.7 | 74.91% | 82.29% | +7.38% | 31.8 |
| `set_000387.json` | `mid75_80` | 14 | 4 | 1584.3 | 75.52% | 81.72% | +6.20% | 31.6 |
| `set_000584.json` | `mid80_85` | 26 | 4 | 862.7 | 77.51% | 82.94% | +5.43% | 31.0 |
| `set_000694.json` | `mid75_80` | 15 | 3 | 1152.5 | 80.86% | 84.20% | +3.34% | 32.1 |
| `set_000781.json` | `dense85` | 25 | 3 | 676.8 | 81.84% | 87.07% | +5.23% | 31.5 |
