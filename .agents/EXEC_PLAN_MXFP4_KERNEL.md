# ExecPlan: MXFP4 Tensor-Core Kernels for GPT-OSS MAX

## Purpose

Enable GPT-OSS MoE layers to run entirely on GPU without inflating MXFP4 weights to BF16 in HBM. This plan delivers tensor-core kernels that decode MXFP4 (E2M1 + E8M0) blocks on the fly, feed BF16 WGMMA instructions, and integrate with MAX graphs so MXFP4 inference becomes the default path on H100. After completing this plan, a user can build the Mojo kernels via Bazel, set `GPTOSS_MXFP4_KERNELS`, start MAX, and observe harmony responses streaming tokens computed by the fused MXFP4 kernels at H100 throughput.

## Background

MXFP4 stores two FP4 codes per byte plus an 8-bit scale per 32-element group. Current kernels tile into shared memory and run scalar FMAs, so H100 occupancy is poor and VRAM must hold BF16 copies. NVIDIA’s Triton example for GPT-OSS instead dequantizes inside the kernel and feeds BF16 WGMMA instructions. Modular MAX exposes `layout.tma_async` and `layout.tensor_core_async` to replicate that flow in Mojo. This plan mirrors Triton’s structure:

1. TMA (Tensor Memory Accelerator) loads BF16 activations (matrix B) into shared memory with double buffering.
2. Packed MXFP4 weights plus scales stream via regular async copies, decode to BF16 in registers, and store into tensor-core-friendly shared layouts.
3. Warp-group MMA (WGMMA) instructions compute BF16×BF16→FP32 with per-block Split-K accumulation, then epilogues write BF16 outputs.

## Scope

Touched components:

- `packages/mojo-kernels/kernels/mxfp4_kernels.mojo`: replace the naive GPU matmul/grouped-matmul with Tensor-Core/TMA implementations, add GPU paths for quantize/dequant/matvec.
- `packages/mojo-kernels/kernels/BUILD.bazel`: no change expected beyond dependencies.
- `packages/gpt_oss_max/mxfp4_linear.py`: allow block-size overrides and Split-K tuning knobs.
- `tools/mxfp4_gpu_repro.py` + `packages/mojo-kernels/__tests__/test_mxfp4_kernels.py`: extend tests to cover GPU matmul/grouped matmul and expose the new env toggles.
- Documentation: update `packages/mojo-kernels/kernels/AGENTS.md` and `.agents/EXEC_PLAN.md` progress entries.

Out of scope: Responses API surfaces, RunPod automation, or non-MXFP4 kernels.

## Constraints and Definitions

- **MXFP4 group size (QK)**: 32 elements share one E8M0 scale byte.
- **BLOCK_M / BLOCK_N / BLOCK_K**: compile-time tile sizes for the tensor-core kernel; default 128×128×64 to align with WGMMA shapes.
- **Split-K**: grid dimension along K reducing partial tiles via FP32 atomics. Needed because GPT-OSS inference often has small M.
- **TMA**: Hopper hardware engine for async copy from HBM to shared memory. Mojo exposes this via `layout.tma_async` and requires `SharedMemBarrier` objects per stage.
- **TensorCoreAsync**: Mojo helper that issues WGMMA instructions when tensors are stored in layouts produced by `tile_layout_k_major` or `tile_layout_mn_major`.
- **Stages**: we double-buffer A/B tiles; stage index toggles 0/1.

## Implementation Plan

### Milestone 1 — Kernel Scaffolding and Config

1. Define a `KernelConfig` struct in `mxfp4_kernels.mojo` with `block_m`, `block_n`, `block_k`, `split_k`, and `stages`. Pull defaults from constants but allow overrides via `compiler.config` or env variables (read once at module import).
2. Add helpers that decode env vars (e.g., `GPTOSS_MXFP4_BLOCK_M`, `...BLOCK_N`, `...BLOCK_K`, `...SPLIT_K`, `...STAGES`). Document these in `AGENTS.md`.
3. Refactor the existing GPU matmul entrypoints to call a new `_mxfp4_launch_tensor_core` function that sets up grid dims based on config (including Split-K along `grid_z`). Guard fallback to the old FMA kernel behind `GPTOSS_MXFP4_DISABLE_WGMMA=1` for debugging.

### Milestone 2 — TMA Pipeline for Activations (Dense Input)

1. Import `layout.tma_async` pieces: `TMATensorTile`, `SharedMemBarrier`, `create_tma_tile`, `PipelineState`.
2. Inside the new kernel, create a TMA descriptor for the dense BF16 input matrix (`B`). Because upstream still feeds float32, add a staging tensor that casts to BF16 before issuing TMA (or reinterpret if inputs are already BF16).
3. Allocate shared-memory buffers for `block_m × block_k` activations using `tile_layout_k_major[DType.bfloat16, BLOCK_N, BLOCK_K]`. Use `SharedMemBarrier.expect_bytes` and `async_copy` to prime stage 0 and keep the pipeline full.
4. Ensure `expected_bytes` includes both activation tile size and our manual byte copies for packed weights. The entire CTA (128 threads) must participate in barrier waits.

### Milestone 3 — Packed MXFP4 Decode to Tensor-Core Layout

1. Allocate shared-memory buffers for the dequantized weights using `tile_layout_k_major[DType.bfloat16, BLOCK_M, BLOCK_K]` so TensorCoreAsync sees the expected swizzle.
2. For each stage, assign subsets of threads to:
    - Load packed bytes for `BLOCK_M × BLOCK_K`/2 pairs from HBM into registers.
    - Load the matching E8M0 scales.
    - Decode via LUT (`MXFP4_LUT`) into BF16 values multiplied by the decoded scale. Use SIMD operations on `UInt8` to minimize instructions.
    - Write BF16 values into the swizzled shared-memory layout. Provide helpers `store_fp4_pair_to_tile(tile, row, col, values)` to hide layout math.
3. Use two buffers (ping/pong) for the decoded weights to overlap decode with compute. Guard ragged tiles by checking `global_row < M` and `k_base + 32 <= K`.

### Milestone 4 — Tensor Core Compute + Split-K Epilogue

1. Instantiate `TensorCoreAsync[DType.float32, DType.bfloat16, DType.bfloat16, Index(64, 64, 32)]` (or 64×128×32 depending on block). Keep `transpose_b=True` because B is column-major (K×N) but we treat BN as columns.
2. Create a local accumulator tensor sized `(block_m / 64) × (block_n / 64) × (64*64/128)` as in the TMA example.
3. For each stage:
    - Wait for both the activation TMA barrier and the manual decode stage.
    - Call `wgmma_op.wgmma(weight_tile, act_tile, accum_tile)`.
    - `commit_group` and `wait_group` to avoid clobbering registers.
4. After finishing K tiles, write back the FP32 accumulators:
    - If `split_k == 1`, convert to BF16 and store directly to `Y`.
    - If `split_k > 1`, write FP32 partials to `Y_fp32` (either by reinterpreting `Y` as FP32 workspace or by issuing `atomic_add` with `ops.atomic_add` equivalent). Provide CPU fallback for missing atomics.

### Milestone 5 — Grouped Matmul Kernel

1. Reuse the same decode + tensor-core machinery, but make B tiles come from expert-specific dense matrices. Because expert weights are already quantized, treat each expert/out feature pair as a row block.
2. Build a small gather kernel that reorders router-selected tokens into contiguous `BLOCK_M` chunks, then call the shared tensor-core kernel per expert. Alternatively, inside the kernel read assignments and select the right weight pointer when decoding.
3. Support per-token bias addition by extending the epilogue to optionally add `bias[token_idx, :]`.

### Milestone 6 — GPU Paths for Quantize/Dequant/MatVec

1. Provide simple GPU implementations using CTA-level parallelism so MAX can run all ops on GPU. Even if not tensor-core backed, they must avoid host-device hops.
2. Reuse the decode helpers for matvec/matmul to avoid divergence.

### Milestone 7 — Tests and Harnesses

1. Extend `packages/mojo-kernels/__tests__/test_mxfp4_kernels.py`:
    - Enable GPU matmul/grouped matmul assertions when `accelerator_count() > 0`.
    - Add fixtures that set env overrides for tile sizes and `GPTOSS_MXFP4_DISABLE_WGMMA` to exercise both code paths.
2. Update `tools/mxfp4_gpu_repro.py` to expose flags for block sizes, stages, and disable toggles; log them to the JSON payload.
3. Run `pixi run test-kernels` (CPU) and, on H100, `GPTOSS_RUN_MOJO_TESTS_GPU=1 pixi run test-kernels` plus `tools/mxfp4_gpu_repro.py --device gpu --compare`.

### Milestone 8 — Documentation and Progress

1. Document the new env vars and tuning knobs in `packages/mojo-kernels/kernels/AGENTS.md`.
2. Update `.agents/EXEC_PLAN.md` progress to reflect milestones completed.
3. Record performance data (tile sizes, tokens/sec, VRAM) in the Decision Log once hardware measurements are available.

## Testing Strategy

- CPU: `pixi run test-kernels` should pass everywhere.
- GPU dev node: `GPTOSS_RUN_MOJO_TESTS_GPU=1 pixi run test-kernels` validates tensor-core kernels vs reference. Run with and without `GPTOSS_MXFP4_DISABLE_WGMMA` to ensure fallback parity.
- Repro harness: `pixi run -- python tools/mxfp4_gpu_repro.py --device gpu --compare --kernels packages/mojo-kernels/kernels/dist --log logs/mxfp4.json`.
- Manual MAX smoke test: build kernels, export `GPTOSS_MXFP4_KERNELS`, and run `pixi run -- make max-serve MODEL=openai/gpt-oss-20b MXFP4_MODE=force`. Observe HBM usage near 63 GB and streaming tokens via `pixi run responses-shim`.

## Progress

- [x] Milestone 1 — Kernel scaffolding and config hooks
- [ ] Milestone 2 — Activation TMA pipeline
- [ ] Milestone 3 — MXFP4 decode into tensor-core layout
- [ ] Milestone 4 — Tensor core compute + Split-K epilogue
- [ ] Milestone 5 — Grouped matmul tensor-core path
- [ ] Milestone 6 — GPU quantize/dequant/matvec
- [ ] Milestone 7 — Tests and repro updates
- [ ] Milestone 8 — Documentation + plan updates

## Decision Log

2025-03-05 — Created dedicated ExecPlan so the tensor-core migration can proceed in well-scoped milestones without bloating the repository-wide plan. Mirrors Triton’s H100 kernel structure and captures the env/tiling knobs we need exposed to tune MXFP4 inference.
2025-03-05 — Completed Milestone 1 by adding env-configurable kernel parameters (BLOCK_{M,N,K}, Split-K, stages, and a disable toggle) plus placeholders for the upcoming tensor-core launchers. Current GPU calls still route through the legacy FMA kernel until Milestones 2–4 land.
2025-03-05 — Added the first Tensor Core kernel (`_mxfp4_tensor_core_kernel`) that decodes MXFP4 tiles to BF16 and feeds Hopper WGMMA (64×64×32) for aligned problem sizes. This path is gated on the env-configurable block sizes and currently falls back to the legacy kernel when shapes are ragged; TMA/double-buffering/Split-K are still outstanding.
