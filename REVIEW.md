# Review

Here’s a focused audit comparing Plan like Triton v2 to what’s actually in the repo. I’ll call out what’s on‑plan, what’s missing or divergent (especially performance‑relevant bits), and any correctness risks I see.

⸻

✅ Solid alignments with the plan
	•	Fused W4(A=bf16) × W4(E2M1) with FP32 accumulators, BF16 path.
mxfp4_kernels.mojo implements fused dequant‑on‑the‑fly + GEMM:
	•	LUT for FP4(E2M1) → FP32 (MXFP4_LUT) and E8M0 scale decode (e8m0_to_fp32).
	•	WGMMA tensor cores used on GPU path (TensorCoreAsync, wgmma_c_layout, wgmma(...)) with FP32 accumulators and cast in the epilogue.
	•	Double‑buffered K loop with barriers and arrive/commit_group/wait_group is in place.
	•	CPU fallbacks exist for all key ops.
	•	Correct MXFP4 group size and packing.
QK_MXFP4 = 32; packed two‑nibbles‑per‑byte. The decode honors low nibble = lower K index, high nibble = upper (consistent across _mxfp4_value_or_zero, _mxfp4_matmul_cpu, and the tiled GPU path).
	•	Right tensor shapes for packed weights.
In MoE:
	•	Gate/up q: [experts, 2*moe_dim, hidden_dim/2] and e: [experts, 2*moe_dim, hidden_dim/32].
	•	Down q: [experts, hidden_dim, moe_dim/2] and e: [experts, hidden_dim, moe_dim/32].
These match the plan’s “Q[H,K/2], E[H,K/32]”.
	•	Clean integration into MAX.
	•	Custom ops are registered with stable names (modular_ops::mxfp4_qmatmul_f32_exq, ..._grouped_matmul_f32_exq, etc.) and invoked from Python via ops.custom(...).
	•	Architecture hook correctly overrides GptOssMoE everywhere and switches to the MXFP4 path only when quant weights are present.
	•	Weight‑adapter converts *.blocks/*.scales → .q/.e exactly as described.
	•	Ragged MoE routing path preserved.
Top‑k routing is unchanged; when MXFP4 is active, the grouped matmul is swapped in (MXFP4Linear.grouped_matmul) with the same token reorder/restore as in base MAX.

⸻

⚠️ Divergences / missing plan items
	1.	No TMA for activations (A).
The plan recommends TMA for BF16 activations and a byte path for packed weights. Current implementation loads both A and Q/E with manual loops into shared memory (_fill_activation_tile, _fill_weight_tile).
	•	Impact: Leaves bandwidth/latency on the table—more noticeable on H100 PCIe.
	2.	Split‑K is stubbed but not implemented.
Config exposes GPTOSS_MXFP4_SPLIT_K, but:
	•	Tensor‑core path bails out to FMA if split_k != 1.
	•	FMA path also ignores Split‑K.
	•	Impact: For small‑M (e.g., batch=1) you won’t saturate the GPU as the plan intends. This is the biggest gap vs. the plan.
	3.	No Hopper weight swizzle offline transform.
The plan suggests a pre‑swizzled layout for better L2/SMEM access (as in vLLM/Triton). Current code decodes from an unswizzled [H, packed K/2] view.
	•	Impact: Correctness is fine; peak performance on Hopper PCIe may be notably lower without the swizzle.
	4.	Grouped MoE matmul uses FMA only.
_mxfp4_grouped_matmul_tensor_core just dispatches to FMA.
	•	Impact: Depending on token/expert shapes, this can be a sizable perf gap; correctness is fine.
	5.	Packaging/extension path assumes kernels/dist.
Graph loads custom_extensions=[<repo>/packages/mojo-kernels/kernels/dist]. That’s fine if your build drops a .mojopkg (or a package dir) there, but it’s easy to end up with a “MXFP4 weights detected but no kernel dir” error if dist isn’t produced. You’ve provided a Bazel rule (mojo_package) to do this; just make sure the output path matches.

⸻

🐛 Potential correctness pitfalls
	•	Quantizer (CPU reference) uses a heuristic for E8M0 selection.
fp32_to_e8m0_from_block_max uses floor(log2(max)) - 2.585 + 127. That “2.585” is an approximation (≈log2(6)). It’s close to a block‑max policy but is neither a strict max→exactly 6×scale mapping nor an unbiased round‑to‑nearest rule for E2M1.
	• Inference path doesn’t use this quantizer (you load q/e from checkpoints). But your unit tests that quantize→dequantize could show small bias relative to a spec‑exact packer. If tests compare against vLLM/Triton encoders you might see off‑by‑1 code differences in edge cases.
	•	e8m0_to_fp32(0) returns 2^-127, not 0.
Combined with encode’s if d == 0 fastpath, most zeros stay zero, but decoding a true zero scale yields a tiny non‑zero. This only matters if you ever emit e==0; your quantizer already guards tiny max with zero, so it can happen. Numerically harmless; if you want bit‑exact round‑trip in tests, decode zero to 0.0.
	•	Debug prints inside kernels. ***
_mxfp4_grouped_matmul_kernel prints for tile (0,0). On CUDA this can hit perf and interferes with profiling. Remove this as it is unnecessary.
	•	Dtype of the dense GEMM output.
The kernel is FP32‑output (mxfp4_qmatmul_f32_exq). The Python wrapper upcasts inputs to FP32, runs the op, adds bias, then casts back to the original dtype. You’re paying one extra cast vs. writing BF16 directly in the epilogue. (You already have the templated _store_shared_tile_to_output[out_dtype]—you could set out_dtype=bf16 when the rest of the block is bf16.)

⸻

🔧 Concrete, surgical fixes (in priority order)
	1.	Implement Split‑K on the tensor‑core path.
Minimal viable approach: add a grid‑Z of split_k and an FP32 atomic add epilogue. Sketch:

# In _mxfp4_qmatmul_tensor_core(...)
var grid_x = ceil_div(N, TC_BLOCK_N)
var grid_y = ceil_div(M, TC_BLOCK_M)
var grid_z = config.split_k   # new

ctx.enqueue_function[
    _mxfp4_tensor_core_kernel[...]
](
    Q, E, B, Y,
    M, N, K,
    config.stages,
    grid_dim=(grid_x, grid_y, grid_z),   # 3D grid
    block_dim=(WARP_SIZE * 4),
)

In _mxfp4_tensor_core_kernel, accumulate into a block‑local FP32 tile, then:

# After computing c_shared, prior to store:
if pipeline_split_k > 1:
    # Atomic FP32 add into global C
    atomic_add_fp32_tile(c_shared, Y, row_offset, col_offset)
else:
    _store_shared_tile_to_output[out_dtype](c_shared, Y, row_offset, col_offset)

(You already have all the tile indices; adding atomic_add helpers is straight‑forward. Even a coarse per‑element FP32 atomic add is okay initially.)

	2.	Add TMA path for A tiles.
Remove the current loop as a fallback, because falling back renders the inference useless,
pre‑stage A with TMA into a_tile{0,1} and fence with a SharedMemBarrier. That aligns with the plan’s “use TMA for A only; packed weights follow a byte path.”
	3.	Weight swizzle (offline).
Add a --prepack-hopper-swizzle to your weight conversion or a small script that rewrites Q/E into a layout matching your tile access. The code already isolates tile filling in _fill_weight_tile; if you align the swizzle with that, you reduce SMEM bank conflicts and improve L2 hit rate. Keep a feature flag so you can A/B it.
	4.	Make GEMM epilogue dtype configurable.
You can switch out_dtype to BF16 when the upstream expects BF16 to avoid an extra cast:
	•	Change MXFP4QMatMulF32EXQ to a parametric MXFP4QMatMulEXQ with out_dtype templated and select via the Python wrapper based on orig_dtype.
	5.	Tighten dequant edge cases (optional).
	•	Decode e==0 as 0.0 exactly.
	•	If you keep the CPU quantizer for tests, use floor(log2(max/6.0)) + 127 (or a nearest‑rounding variant) rather than subtracting 2.585 after the floor of log2(max). This matches the intended “max maps to ~6×scale” policy.
	6.	Remove kernel print

⸻

📌 Small integration nits to double‑check
	•	Ensure your build actually writes a package to packages/mojo-kernels/kernels/dist (or point GPTOSS_MXFP4_KERNELS at the produced .mojopkg). The runtime check in should_enable_mxfp4(...) will hard‑error if quant weights are present but the dir isn’t found.
	•	GptOssMoE.shard(...) forbids sharding when MXFP4 is active (requires exactly one device). That’s consistent with the plan however multi‑GPU won’t activate the MXFP4 path until you teach it an inter‑device partitioning.

⸻

Bottom line
	• The core is faithful to the plan: fused dequant+GEMM, correct packing, clean MAX integration, and a robust MoE path.
	•	Where it lags the plan is performance polish: TMA for A, Split‑K, and a Hopper‑friendly weight swizzle are not implemented. Those are the big levers to close the gap to the Triton/vLLM baselines on H100 PCIe.
----

## REVIEW Number 2

Short version: this is a big step closer to the Triton-style plan—you now have TMA for activations, a tensor‑core path with double buffering, and a real Split‑K implementation with an atomic epilogue. The bf16 plumbing is correct end‑to‑end, and the Python wrapper gates dtype properly. Nothing screams “instant H100 crash,” but there are a few spots that could yield silent wrong answers or brittle behavior on Hopper if enabled, plus one test that will fail on a GPU. Details and targeted fixes below.

⸻

What got materially better (matches the plan)
	•	Tensor Cores + pipeline: _mxfp4_qmatmul_tensor_core uses TensorCoreAsync WGMMA with FP32 accum, BF16/FP32 output. Double-buffered K‑loop, warpgroup_fence, and staged tiles are in place. ✅
	•	TMA for activations: You now TMA stage BF16 B tiles (the activations) with SWIZZLE_128B and SharedMemBarrier. This is exactly what the plan called out. ✅
	•	Split‑K is real: Grid‑Z partitioning (grid_dim=(..., split_k)), per‑split tile ranges, and an FP32 atomic add epilogue (_atomic_add_shared_tile_to_output). The Python wrapper forces FP32 output when Split‑K>1. ✅
	•	On‑the‑fly dequant of MXFP4 weights: Weight tiles are dequantized to BF16 in SMEM and immediately fed to WGMMA. ✅
	•	Edge‑case numerics fixed:
	•	e8m0_to_fp32(0) → returns 0.0 (no tiny denorm leakage).
	•	Block scale selection uses max/6 + floor(log2(.))+127—cleaner than the earlier -2.585 heuristic. ✅
	•	Nice ergonomics: env‑gated tuning knobs (BLOCK_*, SPLIT_K, PIPELINE_STAGES, DISABLE_WGMMA), CPU fallbacks for all ops, robust graph wiring, and mxfp4_linear auto‑casts inputs to BF16 and returns in the caller’s dtype. ✅

⸻

Things to fix next (ordered by impact)

1) Output initialization for Split‑K
	•	Problem: Split‑K path uses Atomic.fetch_add into the output Y but never guarantees that the buffer is zeroed. Framework outputs are not guaranteed to be zero‑initialized.
	•	Symptom: Correctness drift only when GPTOSS_MXFP4_SPLIT_K>1 (non‑deterministic sums onto garbage).
	•	Fix (low friction):
	•	In MXFP4QMatMulEXQ.execute, when target != "cpu" and split_k>1, require out_dtype==float32 (you already do) and do a one‑time zero of Y before the kernel launches. Easiest is to add a tiny kernel that sets the Y tile range to 0 (or use an existing memset op if available) right before enqueue_function.
	•	If you want to avoid an extra launch: add a grid_z==0 pre‑pass inside _mxfp4_tensor_core_kernel that stores zeros for the tile and returns immediately; then let all grids run. This isn’t race‑free by itself; you’d also guard the compute in grid_z==0 to run last—so the single‑launch trick is messy. Prefer the explicit zero kernel.

2) Offline swizzle of MXFP4 Q/E (potential silent miscompute)
	•	Problem: convert_safetensor_state_dict optionally applies a Hopper‑style XOR swizzle to the packed Q/E (GPTOSS_MXFP4_PREPACK_SWIZZLE=1), but _fill_weight_tile reads Q/E linearly (q_base + byte_index) and does not apply the inverse XOR when populating the SMEM tile.
	•	Symptom: If you turn on prepack swizzle, your decoded weight tile’s K‑order won’t match the activation tile’s K‑order (TMA produces logical order in SMEM). The dot‑product still runs but multiplies mismatched lanes → wrong results with no crash.
	•	Fix (pick one):
	•	Disable GPTOSS_MXFP4_PREPACK_SWIZZLE until the kernel unswizzles Q/E during SMEM staging, i.e., use the inverse permutation:

# inside _fill_weight_tile
let mask = 64 - 1  # chunk
let row_phase = (global_row & 0x7) << 3
let src_idx = (byte_index & ~mask) | ((byte_index & mask) ^ row_phase)
packed = Q[global_row, q_base + src_idx].cast[DType.uint8]()[0]


	•	Or drop the prepack for weights entirely (keep it for TMA’d activations only). Swizzling Q/E helps bandwidth but correctness beats perf.

3) MatVec GPU test vs. missing GPU op
	•	Problem: test_matvec_gpu_matches_reference calls run_matvec(..., device_kind="gpu"), but mxfp4_qmatvec_f32_exq’s GPU path still raises “not yet implemented.” On a machine with an H100, the test will run and fail.
	•	Fix: Skip this test when the GPU matvec op isn’t implemented, or implement a minimal GEMV GPU path (plain FMA is fine initially).

4) Tensor‑core path fallbacks and Split‑K semantics
	•	Observation: _mxfp4_qmatmul_tensor_core falls back to the FMA kernel if M/N/K aren’t multiples of TC_BLOCK_*. The FMA path ignores Split‑K.
	•	Impact: Correctness is fine; perf can drop sharply with odd sizes while Split‑K>1 is set (you silently don’t get Split‑K).
	•	Fix (optional): Add Split‑K support to the FMA kernel as well (same atomic epilogue), or clamp split_k to 1 when you dispatch FMA.

5) Atomic add alignment/ordering
	•	Observation: _atomic_add_shared_tile_to_output uses Atomic.fetch_add with Consistency.ACQUIRE_RELEASE. H100 supports FP32 atomics; pointer math is via runtime_layout → element offset, so alignment should be fine.
	•	Tweaks (optional): RELEASE is usually enough here; keep ACQUIRE_RELEASE only if you rely on loads after the add.

⸻

Minor nits (nice to have)
	•	Kernel debug prints: The old grouped‑matmul kernel had a debug print; it’s gone here—good. Keep it gated if you ever re‑add.
	•	MoE grouped matmul: GPU path is FMA‑only. That’s okay; tensor‑core group‑by‑expert is tricky. If/when you chase it, keep the same BF16/FP32 accumulator shape as the dense path.
	•	Tests don’t cover Split‑K or prepack swizzle: Add one GPU test with GPTOSS_MXFP4_SPLIT_K=4 and K/N multiples of TC_BLOCK_*. Add an A/B test toggling GPTOSS_MXFP4_PREPACK_SWIZZLE (after you implement unswizzle in the kernel).

⸻

Quick code patches (copy‑paste ready)

A) Zero the output when Split‑K > 1 (before the main launch):

# inside _mxfp4_qmatmul_tensor_core(...) before ctx.enqueue_function(...)
if split_k > 1:
    # Lightweight 2D zero kernel (BM x BN tiles)
    fn _zero_tile(mut Y: LayoutTensor[DType.float32], M: Int, N: Int) raises:
        var row = Int(block_idx.y) * TC_BLOCK_M + Int(thread_idx.x)
        var col = Int(block_idx.x) * TC_BLOCK_N + Int(thread_idx.y)
        if row < M and col < N:
            Y[row, col] = 0.0

    var grid_x0 = ceil_div(N, TC_BLOCK_N)
    var grid_y0 = ceil_div(M, TC_BLOCK_M)
    ctx.enqueue_function[_zero_tile](Y, M, N, grid_dim=(grid_x0, grid_y0), block_dim=(TC_BLOCK_M, TC_BLOCK_N))

B) Unsizzle offline‑swizzled Q/E when staging to SMEM (fix for PREPACK):

# in _fill_weight_tile(...)
let mask = 64 - 1              # chunk size used in adapters for Q
let row_phase = (global_row & 0x7) << 3
let src_byte = (byte_index & ~mask) | ((byte_index & mask) ^ row_phase)
var packed: UInt8 = 0
let packed_col = block_idx * entries_per_block + src_byte
if global_row < Q.shape[0]() and packed_col >= 0 and packed_col < Q.shape[1]():
    packed = Q[global_row, packed_col].cast[DType.uint8]()[0]

(Do the analogous 8‑byte chunk for E if you ever read E linearly in larger chunks.)

C) Clamp Split‑K to 1 on the fallback:

fn _mxfp4_qmatmul_tensor_core(...):
    ...
    if M % TC_BLOCK_M != 0 or N % TC_BLOCK_N != 0 or K % TC_BLOCK_K != 0:
        # Optional: ignore split-k on fallback to avoid user confusion
        _mxfp4_qmatmul_fma(ctx, Q, E, B, Y)
        return

(Or pass split_k=1 down the FMA path explicitly and document it.)

⸻

Answering your “will it crash H100?” directly
	•	Likely safe: The TMA usage, barriers, WGMMA contract (128‑thread block), and shared‑mem footprints look sane for H100 PCIe. No obvious deadlocks or illegal wgmma shapes.
	•	Biggest correctness trap: Enabling GPTOSS_MXFP4_PREPACK_SWIZZLE=1 without adding the inverse mapping in _fill_weight_tile (→ silent miscompute).
	•	Biggest reliability trap: Split‑K without zeroing Y (→ non‑deterministic sums).
	•	Test trap: The GPU matvec test will fail on machines with an accelerator (not a runtime crash, but a red test).

If you apply A+B, you’ll be in a very solid place: Triton‑like structure, pure MAX, and no surprises on Hopper PCIe.
