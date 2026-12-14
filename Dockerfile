# syntax=docker/dockerfile:1

# ==============================================================================
# Stage 1: Build optimized Rust release binary (`fabric-nest`)
# ==============================================================================
FROM rust:1-slim-bookworm AS builder

# Allow overriding target-cpu:
# - Default `-C target-cpu=native` maximizes AVX2/AVX-512 performance on the machine building the image.
# - Use `--build-arg RUSTFLAGS="-C target-cpu=x86-64-v3"` if pushing one image to share across different x86_64 CPUs.
ARG RUSTFLAGS="-C target-cpu=native"
ENV RUSTFLAGS=${RUSTFLAGS}

WORKDIR /build/fabric-nest

# Cache dependencies separately from source changes (100% offline vendored build)
COPY fabric-nest/Cargo.toml fabric-nest/Cargo.lock ./
COPY fabric-nest/.cargo ./.cargo
COPY fabric-nest/crates ./crates
COPY fabric-nest/vendor ./vendor
RUN mkdir src \
    && echo "pub const DEFAULT_TIME_LIMIT_SECS: f64 = 105.0;" > src/lib.rs \
    && echo "fn main() {}" > src/main.rs \
    && cargo build --release --locked --offline \
    && rm -rf src

# Build actual library & solver binary (opt-level=3, fat LTO, codegen-units=1)
COPY fabric-nest/src ./src
RUN touch src/lib.rs src/main.rs && cargo build --release --locked --offline

# ==============================================================================
# Stage 2: Minimal offline runtime with `fabric-nest` + Python 3 tools
# ==============================================================================
FROM debian:bookworm-slim AS runtime

RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

COPY --from=builder /build/fabric-nest/target/release/fabric-nest /usr/local/bin/fabric-nest
COPY tools ./tools
COPY stress_tests ./stress_tests
COPY train ./train

# Default entrypoint runs `fabric-nest` directly (pass `--help` by default).
# Override `--entrypoint python3` to run `tools/benchmark.py` or `tools/render_svg.py`.
ENTRYPOINT ["fabric-nest"]
CMD ["--help"]
