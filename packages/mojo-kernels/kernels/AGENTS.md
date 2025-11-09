# Kernel Work Notes

## Current Status
- Tensor-core MXFP4 matmul path is available when matrix dimensions are multiples of the env-configurable tile sizes (defaults 128×128×64). Activations stream through Hopper TMA with double buffering while MXFP4 weights decode directly into Tensor Core layouts.
- Legacy 16×16×64 FMA kernel remains as a fallback for ragged shapes or when `GPTOSS_MXFP4_DISABLE_WGMMA=1`.
- Weight decode helpers (`unit_from_code`, `decode_byte_pair`) must remain numerically identical to the CPU reference — adjust once, reuse everywhere.
- Split-K (grid-z + atomic epilogue) is wired behind `GPTOSS_MXFP4_SPLIT_K`; keep FP32 outputs when you increase it.
- Offline pre-swizzle for MXFP4 `.q/.e` tensors is available via `GPTOSS_MXFP4_PREPACK_SWIZZLE=1` so Hopper loads align with the Tensor Core layout.

## Build/Test Checklist
- `pixi run test-kernels` exercises the CPU reference ops; run on any machine before pushing.
- `pixi run build-kernels` builds the Mojo package via Bazel and copies it into `packages/mojo-kernels/kernels/dist/` with metadata. Point `GPTOSS_MXFP4_KERNELS=$(pwd)/packages/mojo-kernels/kernels/dist` before launching MAX.
- `tools/mxfp4_gpu_repro.py --device gpu --kernels packages/mojo-kernels/kernels/dist` is the deterministic repro harness when you have GPU access.
- Kernel launch parameters are tunable through env vars read at compile time: `GPTOSS_MXFP4_BLOCK_M`, `GPTOSS_MXFP4_BLOCK_N`, `GPTOSS_MXFP4_BLOCK_K`, `GPTOSS_MXFP4_SPLIT_K`, `GPTOSS_MXFP4_PIPELINE_STAGES`, and `GPTOSS_MXFP4_DISABLE_WGMMA`. Leave them unset for the defaults baked into `mxfp4_kernels.mojo`.

## When on H100
1. Read `PLAN_LIKE_TRITON_UPDATE.md` for the Triton-style design (TMA, BF16 WGMMA, Split-K).
2. Use Modular's benchmarking helpers:
   - `modular/examples/custom_ops/benchmarks.mojo` shows how to wrap custom ops in a benchmark harness.
   - `modular/max/tools/benchmarks` (see repo CLAUDE) describes the official MAX perf scripts.
3. Capture perf + correctness:
   - Run `tools/mxfp4_gpu_repro.py --compare` to diff GPU vs CPU outputs.
   - Use MAX's `max bench` (documented in the Modular repo CLAUDE) for latency/throughput numbers; log them in `.agents/EXEC_PLAN.md`.

## Handy References
- Modular repo: `max/kernels/src/linalg/grouped_matmul_sm100.mojo`, `layout/tma_async.mojo`, `layout/tensor_core_async.mojo` for WGMMA patterns.
- GPT-OSS repo: `responses/tools` and `examples` for Harmony/tool semantics.
- ExecPlan Milestone 2 details the exact TODO sequence once the H100 environment is available.
