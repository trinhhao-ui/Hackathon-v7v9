# Third-Party Licenses & Notices

This project vendors and links the following open-source crates for 100% offline execution:

## 1. `sparrow` (v0.3.0, commit `6186a79`)
- **Upstream:** https://github.com/JeroenGar/sparrow
- **License:** MIT License
- **Local path:** `fabric-nest/crates/sparrow/`
- **Modifications:** Stripped `cli/` binary crate, added `rng_from_seed` helper in `src/lib.rs`, and added `BasicHazardEntity::Hole` / `InferiorQualityZone` loss quantification in `src/quantify/tracker.rs`, `src/eval/collision_loss.rs`, and `src/util/assertions.rs`.

## 2. `jagua-rs` (v2.0.0)
- **Upstream:** https://github.com/JeroenGar/jagua-rs
- **License:** Mozilla Public License 2.0 (MPL-2.0)
- **Local path:** `fabric-nest/crates/jagua-rs/`
- **Modifications (per MPL-2.0 §3.3):**
  - `src/probs/spp/entities/strip.rs`: Added `pub zones: Vec<InferiorQualityZone>` and `Strip::new_with_zones` / `Strip::set_zones` so SPP `Container` construction forwards quality-0 defect/frozen-obstacle zones.
  - `src/probs/spp/entities/problem.rs`: Cloned `Strip` where moved after removing `Copy` derive.

## 3. `mimalloc` (v0.1.x)
- **Upstream:** https://github.com/purpleprotocol/mimalloc_rust / https://github.com/microsoft/mimalloc
- **License:** MIT License
- **Usage:** Global allocator (`#[global_allocator]`) in `fabric-nest/src/main.rs`.
