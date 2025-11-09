# Plan like triton

Below is a cohesive, end‑to‑end plan to implement the MXFP4 MoE path for GPT‑OSS‑120B on a single H100 using Modular
MAX + Mojo nightly (v27‑ish), mirroring the Triton implementation’s behavior without the PyTorch detour.

⸻

1) Weight format & prepack (offline)

Ground truth to match
GPT‑OSS uses MXFP4 for MoE weights only; attention and the rest stay in BF16. MXFP4 = FP4(E2M1) elements + a shared E8M0
power‑of‑two scale per 32 consecutive elements; two FP4 values are packed per byte. vLLM’s writeup confirms the k=32
block size and on‑the‑fly unpack in the kernel; it also notes that the Triton kernel on Hopper is the recommended path
and uses a swizzled layout for good L2/SMEM behavior. ￼
OCP spec gives the FP4(E2M1) encoding and that OCP’s MX formats use E8M0 for the block scale. ￼
OpenVINO’s reference implementation also recommends group size 32 for E2M1 blocks. ￼

Prepack step (Python)
• Inputs: expert weight matrices W_expert as BF16/FP16.
• Outputs: for each expert, produce
• Q: uint8 tensor of shape [M, K/2] (two 4‑bit values per byte), row‑major;
• S: uint8 tensor of shape [M, K/32] for E8M0 exponents (power‑of‑two scales), one per 32 weights;
• optional tile‑swizzled reorder to match the kernel’s BN×BK tiling (see §3).
• Algorithm: for each group of 32, compute an E8M0 exponent (just the exponent field; scale = ldexp(1.0f, exp - 127))
and quantize 32 values to E2M1 (with clamp/saturate as per OCP). Store two FP4 nibbles in each byte. ￼

Why: minimizes VRAM and enables streaming decompression in the kernel; you never materialize full‑precision weights in
device DRAM.

⸻

2) MAX custom op scaffold (graph side)

Define a GPU op that fuses MoE gather/compute/scatter for a single token (batch=1). The op takes the token’s hidden
state x, the top‑k=4 expert indices and gates, and the per‑expert Q/S buffers, and writes the fused FFN result.

Skeleton (Mojo, omitting boilerplate):

@compiler.register("mxfp4_moe_ffn")
struct MXFP4MoEFFN:
@staticmethod
fn execute[target: StaticString](
out: OutputTensor, # [hidden_dim]
x: InputTensor[dtype = DType.bfloat16, rank = 1],
topk_idx: InputTensor[dtype = DType.uint16, rank = 1], # length 4
topk_gate: InputTensor[dtype = DType.float32, rank = 1],
experts_Q: Variadic[InputTensor[dtype = DType.uint8, rank = 2]], # one per expert shard/tile
experts_S: Variadic[InputTensor[dtype = DType.uint8, rank = 2]],
ctx_ptr: DeviceContextPtr,
) raises:
if target == "gpu":
_mxfp4_moe_ffn_gpu(out, x, topk_idx, topk_gate, experts_Q, experts_S, ctx_ptr)
else:
_mxfp4_moe_ffn_cpu(out, x, topk_idx, topk_gate, experts_Q, experts_S, ctx_ptr)

This follows MAX’s custom op pattern and passes a DeviceContextPtr for launching your GPU kernel(s). ￼

⸻

3) Kernel design (H100‑tuned)

Core idea: exactly like Triton matmul_ogs on Hopper—decompress FP4→BF16 on‑the‑fly, then do tensor‑core MMA—but
implemented with Mojo primitives. ￼

3.1 Tiling & launch geometry
• Pick tiles to match Tensor Core fragments and SMEM: e.g. BM×BN = 128×128, BK = 256.
• One thread block per output tile; one kernel launch per expert (or loop top‑k=4 experts inside the kernel to fuse
gather/scatter).
• Use SMEM staging for A/B tiles and async DRAM→SRAM copies to overlap transfers and MMA. Mojo provides
copy_dram_to_sram_async, async_copy_wait_all, and barrier(). ￼

3.2 Packed MXFP4 decode (in‑kernel)
• Load a [BM, BK/2] byte tile for weights and a [BM, BK/32] tile for scales into shared memory:

var Wp_smem = LayoutTensor[
DType.uint8, Layout.row_major(BM, BK // 2), MutAnyOrigin,
address_space = AddressSpace.SHARED
].stack_allocation()

var Se_smem = LayoutTensor[
DType.uint8, Layout.row_major(BM, BK // 32), MutAnyOrigin,
address_space = AddressSpace.SHARED
].stack_allocation()

	•	Unpack two FP4 nibbles per byte (lo = b & 0xF, hi = b >> 4) and decode to BF16. You can either:
	•	(Recommended for robustness): use a 16‑entry LUT (E2M1 with bias=1; see OCP Table 5) and multiply by scale = ldexp(1.0f, exp - 127) from E8M0 to get a BF16 weight; or
	•	(If available): convert through DType.float4_e2m1fn and cast to BF16.

We prefer the LUT because it’s trivial and avoids relying on packed FP4 memory semantics; the E2M1 table (±6.0 max
normal, ±1.0 min normal, ±0.5 subnormals) is normative. ￼

3.3 Tensor‑core matmul & accumulation
• Keep x (the activation vector) in BF16 registers/SMEM; multiply decompressed W_tile (BF16) × x_tile (BF16) via MAX’s
Tensor Core interface (BF16 MMA) and accumulate to FP32 or BF16, then cast output to BF16/FP32 as your model graph
expects. The “Kernel 7” tutorial shows the Tensor‑Core pattern (TensorCore[ ... ].mma_op/load/store). ￼

3.4 Fusing MoE gather/scatter (single pass)
• For batch=1, loop over the 4 experts selected by the router inside the kernel:
1. Select expert tiles (using precomputed swizzled layout for coalesced reads),
2. Decompress+MMA into a per‑token output buffer (register tile),
3. Multiply by the gate scalar and accumulate.
• This reproduces Triton’s “OGS” behavior—no extra DRAM traffic for intermediate expert outputs. ￼

3.5 Use Hopper‑friendly primitives
• Async copies + double buffering of [BK] tiles (issue next copy_dram_to_sram_async while MMA runs).
• Shared‑memory tiling with layouts chosen to avoid bank conflicts.
• Consider a light thread‑block swizzle to improve L2 residency (mirrors Triton’s “swizzling optimization”). ￼

⸻

4) Kernel launch from the op

Inside _mxfp4_moe_ffn_gpu(…), get the device context and launch with checked dispatch:

fn _mxfp4_moe_ffn_gpu(..., ctx_ptr: DeviceContextPtr) raises:
var ctx = ctx_ptr.get_device_context()

    @parameter
    fn mxfp4_mma_kernel(
        x: LayoutTensor[DType.bfloat16, Layout.row_major(HID), MutAnyOrigin],
        Q: LayoutTensor[DType.uint8, Layout.row_major(M, K // 2), MutAnyOrigin],
        S: LayoutTensor[DType.uint8, Layout.row_major(M, K // 32), MutAnyOrigin],
        y: LayoutTensor[DType.bfloat16, Layout.row_major(M_OUT), MutAnyOrigin],
        gate: Float32,
    ):
        # ... tiling, async copy, unpack FP4->BF16, tensor-core MMA, accumulate * gate ...

    # Loop over top-4 experts; pass their Q/S tiles and gate scalars:
    for i in range(4):
        let e = topk_idx[i]
        ctx.enqueue_function_checked[mxfp4_mma_kernel, mxfp4_mma_kernel](
            xLT, Q_e_LT, S_e_LT, yLT, topk_gate[i],
            grid_dim = Dim(grid_x, grid_y),
            block_dim = Dim(block_threads)
        )
    ctx.synchronize()

enqueue_function_checked gives you compile‑time type checks on kernel arguments; DeviceContext also offers
compile_function if you want to cache the kernel. ￼

⸻

5) Model graph integration
   • In your MAX Python graph, replace each MoE FFN’s dense linear(s) with an ops.custom("mxfp4_moe_ffn") node and wire
   the appropriate expert shards (Q/S) from a sharded weight container. The op signature mirrors MAX’s recommended
   pattern (output first, target param, DeviceContextPtr last). ￼
   • Keep all attention and non‑MoE layers in BF16 using the stock MAX kernels; the vLLM post notes GPT‑OSS attention is
   already optimized (GQA+sliding window / attention sinks)—no MXFP4 there. ￼

⸻

6) Data layout & swizzling details
   • Row‑major, expert‑local storage for Q and S, but pre‑swizzle to your MMA tile shape so a block can load [BM, BK/2]
   and [BM, BK/32] with coalesced DRAM reads.
   • Scales layout: store contiguous across the K‑tiles so the kernel can load a scale once and broadcast across the 32
   elements it governs—this mirrors Triton’s “5D to 2D” scale layout trick before dot_scaled. ￼

⸻

7) H100‑specific tuning checklist
   • Tile sizes: start with BM=128, BN=128, BK=256 and 2‑stage ping‑pong buffering; measure.
   • Occupancy: aim for 2–4 CTAs/SM (tune shared‑mem bytes and register use).
   • Async copies: always overlap with MMA (copy_dram_to_sram_async, async_copy_wait_all, barrier). ￼
   • Tensor Core path: use MAX’s TensorCore[...] BF16 interface (Kernel 7 pattern). ￼
   • Verification: add a CPU reference (_mxfp4_moe_ffn_cpu) that fully dequantizes and matmuls in FP32 for small shapes.

⸻

8) Why this will fit & perform on a single H100
   • Model size: vLLM reports GPT‑OSS‑120B MoE fits in ~63 GB with MXFP4 for MoE weights only, leaving headroom on an 80
   GB H100 for KV cache + activations. ￼
   • Throughput on Hopper: Because H100 lacks native FP4 tensor‑core MMA, the right play is on‑the‑fly FP4→BF16 with
   tensor‑core MMAs—exactly the Triton approach. Mojo/MAX exposes the same building blocks (async copy, SMEM tiling,
   Tensor Core MMA), so you can match the algorithmic structure while staying in the MAX runtime. ￼

⸻

9) Minimal decode math (for your kernel)
   • E8M0 scale (unsigned) → scale = ldexp(1.0f, Int(exp) - 127) (NaN code maps to “block is NaN”).
   • E2M1 (FP4) LUT (finite):
   • normals: sign × 2^(e‑bias) × (1 + m/2), bias=1 ⇒ max normal ±6.0, min normal ±1.0
   • subnormals: sign × 2^(1‑bias) × (m/2) ⇒ ±0.5
   Use a 16‑element table and multiply by scale. (Values and bias per OCP Table 5.)  ￼

⸻

10) What to ignore from the Torch draft
    • Using PyTorch’s torch.library and wrapping into MAX is unnecessary overhead when you can register the op directly
    in MAX and launch with DeviceContext. ￼
    • Don’t assume an H100 will “use FP4 tensor cores”—it won’t; that path is for Blackwell. Your Mojo kernel should
    decompress to BF16 and use BF16 Tensor Cores. ￼
    • Use Mojo’s real dtype alias float4_e2m1fn if you want typed intermediates; no fp4_e2m1 symbol exists. ￼

⸻

Reference points I used (why they’re credible)
• Modular docs for Mojo/MAX custom ops, GPU memory/tensor APIs, and Tensor‑Core usage — canonical API/spec sources. ￼
• OCP MX spec for the E2M1 (FP4) encoding and E8M0 block scale definition — the standards doc behind MXFP4. ￼
• vLLM blog for GPT‑OSS specifics (MoE=128 experts, k=4, 63 GB weight size, Hopper uses Triton kernel with swizzling) —
the team that shipped production inference paths across H100/BW. ￼
• Triton tutorial on block‑scaled matmul / dot_scaled — shows the layout and scale‑handling we’re mirroring. ￼
• NVIDIA TE docs for datatype support on H100 vs Blackwell (FP8 on Hopper; NVFP4 on Blackwell). ￼
