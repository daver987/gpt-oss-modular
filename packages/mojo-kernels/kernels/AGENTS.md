# Kernel Work Notes

## Current Status
- GPU path uses a 16x16x64 shared-memory tiled kernel that dequantizes MXFP4 blocks on the fly (see `mxfp4_kernels.mojo`).
- Weight decode helpers (`unit_from_code`, `decode_byte_pair`) must remain numerically identical to the CPU reference — adjust once, reuse everywhere.
- Tensor Core/TMA/Split-K are not implemented yet. Milestone 2 in `.agents/EXEC_PLAN.md` outlines the remaining steps for H100 work.

## Build/Test Checklist
- `pixi run test-kernels` exercises the CPU reference ops; run on any machine before pushing.
- `pixi run build-kernels` builds the Mojo package via Bazel and copies it into `packages/mojo-kernels/kernels/dist/` with metadata. Point `GPTOSS_MXFP4_KERNELS=$(pwd)/packages/mojo-kernels/kernels/dist` before launching MAX.
- `tools/mxfp4_gpu_repro.py --device gpu --kernels packages/mojo-kernels/kernels/dist` is the deterministic repro harness when you have GPU access.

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
