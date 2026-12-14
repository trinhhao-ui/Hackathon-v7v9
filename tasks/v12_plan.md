# Plan V12 — Superset × SOTA Fusion (Nền `feat/v11-superset-portfolio`)

## Task 0: Chốt nền từ `feat/v11-superset-portfolio`
- Fetch `origin/feat/v11-superset-portfolio` (`be6e989`), tạo nhánh `feat/v12-superset-sota`.
- Giữ nguyên: đường `classic` (V9 bit-exact), `extended` (V10), `strip_pack_v9.rs`, `Variant Ladder`, watchdog/snapshot (`f648d8d`), `20 adversarial_tests/`, `strat120`, `tools/regression_gate.py`.
- Chạy `cargo test --release --locked -- --test-threads=1` (`-D warnings`) để xác nhận nền xanh.

## Task 1: Spike S0 — Thử nghiệm `sparrow` nguyên bản (≤ 1,5 ngày, ngoài repo)
- Clone & build `sparrow` (`6186a79`) tại `scratch/sparrow-spike` với `--features only_final_svg`.
- Viết `tools/spike_sparrow.py`: đặt `min_item_separation = 1.016`, `strip_height = W + 2.032`, dịch nghiệm về `(-1.016, -1.016)`, verify bằng `fabric-nest --verify-only`.
- Chạy đo trên 30 bài (trích 5 tầng `strat120`, `45 s/bài`, `6` workers):
  - **FullSheet** trên 10 bài `low75` (`N = n_V11_2 + 1`).
  - **SuperBlock** trên 20 bài còn lại (khối `k` bộ `60..110` mảnh), so mật độ khối với V11.2.
- Lưu kết quả vào `tasks/v12_spike.md` rồi xóa thư mục clone tạm.
- **Cổng S0:** GO nếu Full thắng `≥ 3/10` bài `low75` **hoặc** SuperBlock vượt mật độ V11.2 `≥ +2,5%` ở `≥ 6/20` bài. Nếu KILL → chuyển **Task 3'** và giữ Task 7–8.

## Task 2: Vendor offline (`sparrow`, `jagua-rs`, `mimalloc`), vá `Strip.zones`, đồng bộ Docker/CI
- Vendor `sparrow` (lib-only, bỏ `cli/`, tắt xuất SVG), `jagua-rs` (`8a2c655`, `features = ["spp"]`), `mimalloc` (`0.1`) vào `fabric-nest/vendor/`; cấu hình `.cargo/config.toml` build `--offline`.
- Vá ~20 dòng `Strip.zones` (`InferiorQualityZone`) trong `vendor/jagua-rs/src/probs/spp/entities/strip.rs` (giữ header MPL-2.0); ghi notice vào `THIRD_PARTY_LICENSES.md`.
- Gắn `#[global_allocator] MiMalloc` trong `main.rs`; thêm feature `sota-simd = ["sparrow/simd"]`; đổi `panic = "unwind"` (vẫn giữ panic hook snapshot của `f648d8d`).
- Cập nhật `Dockerfile` copy `.cargo/` + `vendor/` để build offline.
- **Cổng:** `cargo test --release --locked --offline` xanh 100%, qua `compliance` gate CI, không tụt `n`.

## Task 3: Cầu nối `sota_bridge.rs` & cứu nghiệm `f32 → f64` + Tail Simplex
- Tạo `fabric-nest/src/solver/sota_bridge.rs`:
  - Ánh xạ `PreparedProblem` ↔ `SPInstance` dùng công thức `(W + 2s, L + 2s)` với `s = 1.016`, dịch `(-s, -s)`.
  - `adaptive_simplify_tol`: `0.0005` cho bài sát trần/nhỏ, `0.0015` cho bài lớn.
  - Đa giác hóa hình tròn ngoại tiếp `M = 48` cạnh; ánh xạ `AllowedAnglesRad`, `allow_flip`, `defect_zones` + `frozen_obstacles` vào `Strip.zones` (`quality = 0`).
  - Cứu nghiệm gần đích (`≤ L + 2s + 28 mm`) bằng `sparrow::repair_near_valid_layout` (`f64`) → `polish_tail_simplex_f64` (Nelder-Mead vùng `350 mm` đuôi phải) → `compact_valid_layout_left` → gán `set_id` đủ quota → `verify_solution`.
- Viết 6 unit test (gồm bài khít `W = 1500` / tròn `R = 750`, roundtrip warm-start, cứu overhang `12 mm`, tail Simplex, lệch quota).

## Task 3' (Dự phòng — chỉ làm nếu Cổng S0 = KILL)
- Port 3 cơ chế cốt lõi của `sparrow` sang `loss.rs` & `sparrow.rs` (`f64`): Quantified Collision Proxy, Uniform + Boundary-Guided Sampler, và lịch 80% Exploration → 20% Compression. Mỗi cơ chế 1 commit, qua cổng `strat120`.

## Task 4: `ThreadBudget` (P-core), `Top-K Diverse Seed Pool (K=3)` & Chế độ 1 — `SotaFullSheet`
- Tạo `thread_budget.rs`: tách 2 `rayon::ThreadPool` sao cho `v11_threads + sota_threads == total_threads`, kẹp `sota_threads ≤ 6` (gọn trong 6 P-core i7-13650HX).
- Nâng cấp `mod.rs`: thêm `DiverseSeedPool` giữ 3 bố cục khác họ tốt nhất ở mức `best_n` (`ClassicV9`, `ExtendedV10`, `SkylineJostle`).
- Tạo `sota_workers.rs`: cài `SotaFullSheet` (bọc `catch_unwind`, chạy khi `total_pieces ≤ 200`, tắt cứng khi `total_pieces > 2.000` để chống OOM bài micro-piece), nộp nghiệm qua cơ chế snapshot sẵn có của `f648d8d`.
- **Cổng:** `low75` thắng `≥ +8` bộ, 5/5 strata không âm qua `tools/regression_gate.py`, `20/20 adversarial_tests/` RAM `< 2.0 GB`.

## Task 5: Chế độ 2 — `Multi-Cut SotaTailWindow` (Biên răng cưa `Variant Ladder`)
- Cài `run_sota_tail_window_loop` trong `sota_workers.rs`: khóa phần băng `CrystalCore` bên trái làm `frozen_obstacles` trong `Strip.zones`, chỉ nén `140` mảnh đuôi (nếu `16 s` chưa hội tụ thì đổi mặt cắt `190` mảnh hoặc đổi hạt giống trong `DiverseSeedPool`).
- Viết 2 unit test (kiểm quota 140/190 mảnh và nhét `+1` bộ vào biên răng cưa sâu `400 mm`).
- **Cổng G1:** `strat120` vượt V11.2 (`2.504`) `≥ +18` bộ, 5/5 strata không âm, `20/20 adversarial_tests/` xanh.

## Task 6: Chế độ 3 — `SotaSuperBlock` (Nén khối `k` bộ `60..120` mảnh phá mốc `90%`)
- Cài `run_sota_superblock_worker`: chọn `k` sao cho `60 ≤ k × pieces_per_set ≤ 120`, nén khối bằng `sparrow`, lát `q = n_target / k` khối + `compact_valid_layout_left` ăn khớp biên + đóng `r = n_target % k` bộ dư bằng `pack_remainders_skyline` hoặc `SotaTailWindow`.
- Cắt lỗ `18 s`: nếu mật độ khối `< required_density - 1,5%` thì chuyển toàn bộ `sota_threads` sang `SotaTailWindow`.
- **Cổng:** Thắng thêm `≥ +8` bộ trên `mid80_85 + pcs650 + dense85` **hoặc** mở khóa `≥ 1` bài `≥ 90%`, 5/5 strata không âm.

## Task 7: Track B Cực hạn — `n_max_geom`, Hotspot `f64`, PGO + Nightly SIMD + P-core i7
- **7a (`geom/offset.rs`):** Cài `compute_geometric_upper_bound` (rotating calipers cho mảnh `min_caliper_width + g > W/2`), kiểm chứng `0` ngoại lệ trên `1.000 train + 150 holdout + 52 stress + 20 adversarial`. Bật dừng tức thì khi `best_n == n_max_geom` (giữ `--early-stop` stagnation tắt mặc định).
- **7b (Hotspot `f64`):** Profile & tối ưu top-3 hàm nóng trong `tuck_piece_leftmost` (`lattice.rs`), `eval_piece_at_bounded` (`loss.rs`), `UniformGrid` (`spatial.rs`) đạt `≥ +25% evals/s`.
- **7c (`tools/build_pgo.ps1`):** Tự động hóa build PGO (`profile-generate` → chạy 50 bài `strat120` → `llvm-profdata merge` → `profile-use` + `-C target-cpu=native`), đối chứng thêm `nightly --features sota-simd` và sweep `--threads 12..20` trên máy thi **i7-13650HX**.

## Task 8: `policy.rs` (0% Leakage), Vòng Chung kết Readiness & Nghiệm thu 1.000 CI
- Viết `tools/fit_policy.py` (5-Fold CV chỉ trên `train/`, tuyệt đối không chạm `holdout/`) sinh `fabric-nest/src/solver/policy.rs` chọn `(SotaStrategy, sota_threads, simplify_tol)`.
- Thêm chế độ Chung kết `--mode min-length --target-sets <N>` và unit test tổ hợp ràng buộc `defect_zones` + `AllowedAnglesRad` + `allow_flip`.
- Nghiệm thu **Cổng G3**:
  - `cargo test --release --locked --offline -- --test-threads=1` (`-D warnings`) 100% PASS.
  - `52/52 stress_tests/`, `20/20 adversarial_tests/` (`RAM < 2 GB`, `time ≤ soft + 5 s`), Docker `network_mode: none`.
  - Chạy **1.000 `train/` + 150 `holdout/`** trên GitHub Actions, đạt `tools/regression_gate.py --ref v11_1ci_n --strict-strata low75,mid75_80,mid80_85,pcs650,dense85 --require-total-nonneg`, xuất `tasks/v12_results.md`.
  - Build binary thi đấu cuối cùng bằng `tools/build_pgo.ps1` trên máy **i7-13650HX**.
