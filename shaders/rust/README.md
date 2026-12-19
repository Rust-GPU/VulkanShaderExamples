# Rust-GPU Shaders

This folder contains shaders written in Rust using [rust-gpu](https://github.com/Rust-GPU/rust-gpu). Rust-GPU allows writing GPU shaders in Rust, which are then compiled to SPIR-V.

## Requirements

- Rust toolchain (install from https://rustup.rs/)
- cargo-gpu (automatically installed by the compilation script)
- Vulkan 1.2 or higher

## Compilation

To compile the shaders, run:

```bash
python compileshaders.py
```

This script will:
1. Install cargo-gpu if not already installed
2. Use cargo-gpu to build each shader crate
3. Generate separate .spv files for each entry point (vertex, fragment, etc.)

Alternatively, you can compile individual shaders manually:

```bash
cargo gpu build --shader-crate triangle --output-dir triangle
```

## Structure

Each shader example is organized as a Rust crate with individual binaries for each shader stage:
- `src/vertex.rs` - Vertex shader
- `src/fragment.rs` - Fragment shader
- `src/compute.rs` - Compute shader (if applicable)

The compiled SPIR-V files follow the same naming convention as other shader languages:
- `<example>.vert.spv` - Vertex shader
- `<example>.frag.spv` - Fragment shader
- `<example>.comp.spv` - Compute shader

## Tier-1 telemetry (no GPU)

`spirv_stats.py` emits a structural fingerprint per SPIR-V module (instructions/blocks/phi/CFG/variables) using the same field names and semantics as `rustgpu-bench`'s `spirv-stats`, so outputs are interchangeable:

```bash
python3 spirv_stats.py . --lockfile Cargo.lock --markdown -o spirv-stats.json
```

CI also runs `spirv-val --target-env vulkan1.2` on every generated module and fails on drift from the checked-in `.spv` artifacts.

## Tier-2 GPU benchmark (manual / self-hosted GPU runner)

`tier2.json` + `tier2_bench.py` replay the 5 pure-compute rust examples against [botBehavior/rustgpu-bench `ash-bench`](https://github.com/botBehavior/rustgpu-bench/tree/main/tools/ash-bench) on a real Vulkan GPU. It reports driver pipeline-executable statistics (deterministic, gate-able: register/binary/stack) and timestamp timings (report-only; pin an idle GPU, since busy-GPU runs showed 33-46% RSD).

```bash
# build ash-bench (once)
git clone --depth 1 https://github.com/botBehavior/rustgpu-bench /tmp/rustgpu-bench
cargo build --release --manifest-path /tmp/rustgpu-bench/tools/ash-bench/Cargo.toml

# probe + benchmark
/tmp/rustgpu-bench/tools/ash-bench/target/release/ash-bench probe
python3 tier2_bench.py \
  --ash-bench /tmp/rustgpu-bench/tools/ash-bench/target/release/ash-bench \
  --manifest tier2.json --gpu 0 --output tier2-results.json --markdown

# capture / gate deterministic pipeline stats
python3 tier2_bench.py ... --capture-baseline tier2_baseline.json
python3 tier2_bench.py ... --baseline tier2_baseline.json --require-baseline-match
```

The GitHub Actions workflow `.github/workflows/rust-tier2.yml` is `workflow_dispatch`-only and expects a self-hosted runner labeled `[self-hosted, gpu]` with a working Vulkan driver.

## Notes

- rust-gpu is still experimental and may not support all Vulkan features
- Some examples may not be portable to rust-gpu due to language limitations
- The rust-gpu compiler requires a specific nightly toolchain version