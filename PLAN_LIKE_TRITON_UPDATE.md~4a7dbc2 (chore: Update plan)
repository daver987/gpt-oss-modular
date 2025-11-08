# Plan like Triton v2

Great—H100 PCIe (80 GB, ~2 TB/s HBM3) and MAX 27 nightly is a solid target. Below is a single, cohesive plan to bring up
a fused W4A16 (A=BF16 activations, B=MXFP4 weights) GEMM in Mojo/MAX that mirrors the Triton matmul_ogs approach for
Hopper, plus a focused debugging checklist for “CPU works, GPU dies” failures. I’m assuming batch=1, token-parallel
MoE (top‑k=4) as in GPT‑OSS‑120B, and the weights are already in MXFP4 (E2M1) with block size k=32 and E8M0
scales—that’s the format vLLM uses for GPT‑OSS on Hopper and it’s what we want to match (swizzled layout included). ￼

⸻

0) Ground truth & constraints (so we don’t fight the hardware)
   • H100 Hopper has no native FP4 Tensor Cores. Hopper tensor cores accelerate FP8/BF16/FP16/TF32/FP64/INT8; FP4 is
   native only on Blackwell. So on H100 you must dequantize FP4→BF16 on the fly and feed WGMMA (BF16xBF16→FP32) to hit
   peak. ￼
   • H100 PCIe memory system: 80 GB, ~2.0 TB/s HBM3 bandwidth (vs 3.35 TB/s on SXM), and PCIe Gen5 host link. Expect
   slightly lower roofline than SXM; prioritize L2/SMEM reuse. ￼
   • GPT‑OSS‑120B specifics (what Triton/vLLM do on Hopper):
   – MXFP4 group size = 32 elements, two FP4 per byte + 8‑bit scale per group; model size ~63 GB on disk; Hopper kernel
   uses swizzling and packed scales; Split‑K and other heuristics are used to saturate small‑M inference. We replicate
   this policy. ￼
   • Mojo/MAX dtypes exist: Mojo exposes DType.float4_e2m1fn (MXFP4 E2M1) and FP8 e4m3 (float8_e4m3fn). The suggested
   Torch snippet’s DType.fp4_e2m1 name is off; use the Mojo names. ￼
   • TMA dtype restriction gotcha: Mojo’s TMA “tensor map” helper supports a narrow set of element types (
   float32/bfloat16/float8_e4m3fn…). Raw uint8 (our packed FP4) isn’t a supported TMA element type, so you’ll either (a)
   TMA BF16 activations and use regular async copies (or TMA “raw”/byte-path when exposed) for weights/scales, or (b)
   store weights in a TMA-supported view (rare). This restriction is a common bring‑up failure. ￼
   • MX spec: E2M1 layout and E8M0 scales; block size k is part of the format (not fixed by spec). For GPT‑OSS we use
   k=32. ￼

⸻

1) Data layout you should expect (and reproduce)

Weights (B):
• Blocks of 32 FP4 elements share one E8M0 scale byte. Two FP4 nibbles per byte (check nibble order!).
• Swizzled memory layout for Hopper improves L2/SMEM access (vLLM + Triton do this). Pre‑transform and persist this
layout offline so the kernel reads it natively. ￼

Activations (A):
• BF16 tensor (no MX). Optionally pre‑scale or tile‑align to your kernel’s M/N/K multiples.

Scales:
• Separate scale array (1 byte per 32 weights) in a layout aligned with weight swizzle. Store indices consistent with
your K major iteration: scale_idx = (k_inner // 32) inside the tile.

⸻

2) Kernel micro‑architecture (H100, Hopper)

Goal: Fused dequant+GEMM: C[M,N] = A[M,K] (bf16) × B[K,N] (mxfp4,e8m0) with FP32 accumulators, BF16 output.

2.1 Threading & tiles
• Thread block computes one C tile of BLOCK_M x BLOCK_N; loop over K in steps of BLOCK_K.
• Inside the block, use warp‑groups (128 threads) to issue WGMMA ops; pick BLOCK_* as multiples of WGMMA shapes (e.g.,
BLOCK_M,N multiples of 64, BLOCK_K multiple of 32 for BF16 WGMMA).
• For inference M is small: enable Split‑K (grid splits the K‑reduction into S stripes with atomic FP32 adds in
epilogue). This is how SOTA W4A16 kernels saturate Hopper on skinny matmuls. ￼

2.2 Asynchronous pipeline (double‑buffer)
• TMA (Hopper) for A tiles (BF16) into SMEM; async copy (or an available “raw” TMA mode) for packed B/scales into SMEM.
Use double‑buffering (buf0/1) to overlap HBM→SMEM with dequant+WGMMA. Sync with SharedMemBarrier/gpu.barrier
equivalents. ￼
• Keep an eye on SMEM budget: H100 SM allows ~228 KB per SM, ~227 KB max per block. Two buffers × (A‑tile + B‑tile +
scale‑tile) must fit while keeping occupancy. ￼

2.3 Dequant in registers
• Load packed bytes from SMEM into SIMD registers.
• Unpack nibbles: lo = x & 0xF, hi = x >> 4.
• Convert each nibble from E2M1 to BF16. You can:
• Option A (fast + simple): Use a 16‑entry LUT of BF16 base values for E2M1 (subnormals included) and multiply by the
E8M0 scale factor converted to BF16 (2^(exp-127)).
• Option B (typed): Treat nibbles as float4_e2m1fn lanes and cast up to BF16; multiply by decoded E8M0 scale (Mojo
supports float4_e2m1fn). ￼
• Broadcast scales per 32‑element micro‑group and vector‑multiply with the unpacked BF16 lane vector.

2.4 Compute (Tensor Cores)
• Use Mojo’s Tensor Core async module to issue WGMMA (BF16×BF16→FP32).
• While WGMMA is running, prepare the next micro‑tile’s dequant (hide the dequant tax behind compute).
• Accumulate in FP32, keep partials in registers; finalize to BF16 in epilogue. ￼

2.5 Epilogue
• Optional fused bias / activation.
• Split‑K reduction: atomically accumulate FP32 partials to global C for each K‑stripe.
• Cast FP32→BF16 and async store C tile.

⸻

3) Mojo/MAX scaffolding (nightly 27)

Packages/APIs you’ll use (nightly docs):
• GPU launch & introspection: gpu.host.DeviceContext, DeviceFunction (compile & enqueue_function),
occupancy_max_active_blocks_per_multiprocessor, dump_rep. ￼
• Barriers: gpu.sync.SharedMemBarrier (barrier count must match all threads in the block).
• TMA utils: max.ai.kernels.layout.tma_async (Hopper TMA). Mind the dtype limits; use TMA for BF16 A; use supported path
for weights/scales. ￼
• Tensor Core: max.ai.kernels.layout.tensor_core_async (WGMMA wrappers). ￼
• Layout abstractions: Layout / LayoutTensor for typed views/strides and to encode your Hopper swizzle.

Custom op integration:
• Wrap the Mojo kernel as a MAX custom op and load it into PyTorch via max.torch.CustomOpLibrary, then surgically
replace the MoE linear projections (experts & routers) with this op. That’s the supported path to keep the rest of your
PyTorch scaffolding intact. ￼

Note on the Torch suggestion you pasted: using “DType.fp4_e2m1” isn’t correct for Mojo; use DType.float4_e2m1fn. Also,
pushing FP4 elements through TMA as if they were scalar floats will fail—TMA doesn’t accept uint8 element types in
Modular’s TensorMapDataType. Use TMA for A (BF16) and a byte copy for packed weights; dequant happens in‑SM. This is one
of the most common causes of “works on CPU, instantly dies on GPU.” ￼

⸻

4) Concrete shape & memory plan (H100 PCIe)
   • Start with conservative tiles that align to WGMMA while keeping SMEM < ~120 KB per block so you can run ≥2 CTAs/SM
   on PCIe:
   • BLOCK_M = 128, BLOCK_N = 128, BLOCK_K = 128, micro‑tiles of m64n64k32 per warp‑group.
   • Double buffer:
   • A: BLOCK_M × BLOCK_K × 2B (BF16) → 32 KB per buffer
   • B packed: (BLOCK_K × BLOCK_N)/2 bytes (two FP4/byte) → 8 KB per buffer
   • scales: (BLOCK_K × BLOCK_N)/32 bytes → 0.5 KB per buffer
   • Total ≈ ~41 KB × 2 = 82 KB + padding, leaving headroom for registers/occupancy.
   • Split‑K: start with S=4 for M=1; tune to fill all SMs.
   • Swizzle: apply Hopper swizzle offline on B to improve L2/SMEM efficiency (mirrors Triton tutorial and vLLM
   practice). ￼

⸻

5) Pseudocode sketch (Mojo / MAX)

Only the shape—this is not drop‑in code; it’s the layout of the pieces you need.

from gpu.host import DeviceContext, DeviceFunction
from max.ai.kernels.layout import tma_async, tensor_core_async
from max.ai.kernels.layout import Layout, LayoutTensor
from gpu.sync import SharedMemBarrier
from builtin import DType

# Kernel config (compile-time specializable)

const BLOCK_M = 128
const BLOCK_N = 128
const BLOCK_K = 128
const MX_GROUP = 32 # mxfp4 group size

# --- Helper: decode E8M0 scale -> bf16

@inline
fn e8m0_to_bf16(s: UInt8) -> bf16:
# E8M0 is exponent with bias 127; bf16(2^(s-127))
let e: i32 = (s as i32) - 127
return bf16.from_float32( (1.0f32).ldexp(e) )

# --- Helper: unpack 2 fp4 (E2M1) from a byte -> bf16[2], then apply bf16 scale

@inline
fn dequant_byte_e2m1(byte: UInt8, scale_bf16: bf16) -> SIMD[bf16, 2]:
let lo: UInt8 = byte & 0x0F
let hi: UInt8 = (byte >> 4) & 0x0F
# Option A: LUT of 16 base bf16 values for E2M1 (subnormals included)
let base0: bf16 = E2M1_LUT[lo]   # precomputed const table
let base1: bf16 = E2M1_LUT[hi]
return SIMD[bf16,2](base0 * scale_bf16, base1 * scale_bf16)

@kernel
fn mxfp4_w4a16_gemm_kernel(
A_bf16: ptr<bf16, address_space=.GLOBAL>,
B_packed: ptr<UInt8, address_space=.GLOBAL>,
S_e8m0: ptr<UInt8, address_space=.GLOBAL>,
C_bf16: ptr<bf16, address_space=.GLOBAL>,
M: Int, N: Int, K: Int,
lda: Int, ldb_bytes: Int, lds_bytes: Int, ldc: Int,
# optional: swizzle descriptors / tensor maps
):
# 1) set up SMEM double buffers
# A_smem: bf16[2][BLOCK_M][BLOCK_K]
# B_smem: u8  [2][BLOCK_K][BLOCK_N/2]   # packed 2xFP4 per byte
# S_smem: u8  [2][BLOCK_K/MX_GROUP][BLOCK_N]
var barrier = SharedMemBarrier(num_threads=block_dim().x)  # all threads

    # 2) Producer: TMA copy next A tile; async byte copy for B+S
    # 3) Consumer: wait, then
    #    - load A/B/Scales from SMEM into registers
    #    - dequant B: vectorized unpack (SIMD of bytes -> 2*bf16 lanes), multiply by scale_bf16
    #    - feed WGMMA (BF16×BF16→FP32), accumulate
    # 4) Double-buffer across K loop
    # 5) Epilogue: Split-K atomic add (FP32) or direct store; cast FP32→BF16

    # ... implementation elided ...
    return

Tensor Core launch: use tensor_core_async’s WGMMA wrappers. Tile shapes chosen so each warp‑group (128 threads) issues
m64n64k32 (or your target) repeatedly across BLOCK_K. ￼

Graph binding (Python):

import torch, max.torch as maxt
lib = maxt.CustomOpLibrary("/path/to/your_mxfp4_pkg")  # builds & JITs Mojo
mxfp4_mm = lib.ops["mxfp4_w4a16_gemm"]

# Replace expert Linear.forward with custom op

class MXLinear(torch.nn.Module):
def __init__(self, weight_packed, scales, out_features, in_features):
super().__init__()
self.weight_packed = weight_packed # torch.uint8 on CUDA
self.scales = scales # torch.uint8 on CUDA
def forward(self, x_bf16):             # x is bf16
return mxfp4_mm(x_bf16, self.weight_packed, self.scales)

Docs for custom ops and PyTorch interop: follow MAX’s tutorials. ￼

⸻

6) Bring‑up path (so it doesn’t “die instantly”)

Stage A – CPU parity first (sanity):
1. Implement pure‑CPU reference dequant: MXFP4+E8M0 → BF16; verify against the OCP FP4 table (E2M1) for edge values. ￼
2. Confirm nibble order in your serialized weights: known bit‑patterns round‑trip through pack/unpack.

Stage B – GPU “decode only”:

3) Minimal GPU kernel: read packed B+S, decode to BF16 into a scratch buffer; compare to CPU reference for a small
   tile (deterministic values). This isolates TMA/dtype issues.

Stage C – GPU GEMV (no WGMMA):

4) Micro‑tile GEMV (dequant in regs, dot with one activation row) using plain FMA to verify correctness paths and
   indexing of scales.

Stage D – WGMMA + Epilogue:

5) Switch to tensor_core_async WGMMA, FP32 accum, BF16 writeout. Validate numerics vs CPU decode+BF16 GEMM.

Stage E – TMA + Double buffering:

6) Turn on TMA for A and async copies for B+S with double buffers. Add barriers and confirm no data hazards.

Stage F – Split‑K & Swizzle:

7) Enable Split‑K to saturate the GPU at M=1.
8) Pre‑swizzle B to match Hopper‑friendly access and validate again. ￼

Stage G – Model plumbing (MoE):

9) Gate → pick top‑k experts → batched calls into MXLinear; ensure expert sharding order matches your weight pack
   layout.

⸻

7) Debugging: “CPU works, GPU dies instantly” checklist
    1. TMA dtype trap: if you tried to TMA uint8 weight tiles, the tensor‑map creation or copy will fault. TMA only
       supports a few element types; use TMA for BF16 activations and a separate byte path for packed weights/scales. ￼
    2. Barrier mismatch / deadlock: SharedMemBarrier thread count must equal the block’s thread count; all threads must
       hit each barrier on each iteration. This causes “instant hang/crash”.
    3. WGMMA contract: ensure 128‑thread warp‑groups, valid k‑multiple (e.g., 32 for BF16), and proper fragment strides.
       Incorrect blocking yields illegal instruction or garbage. ￼
    4. SMEM over‑subscription: double‑buffer sizing + padding exceeding the per‑block max (≈227 KB) causes launch
       failures. Start with smaller tiles and check occupancy API. ￼
    5. Swizzle/layout mismatch: Hopper swizzle requires consistent index transforms for B and scales. If decode passes
       but GEMM is nonsense, your scale indexing likely doesn’t match the swizzled K/N mapping (common). vLLM’s Hopper
       path notes swizzle‑aware kernels. ￼
    6. Nibble order: Verify whether low nibble = lower K index or vice‑versa in your packer. Many “looks fine on CPU”
       bugs are nibble‑order inversions in the GPU path.
    7. Out‑of‑bounds: double‑check tail guards for ragged K/N (especially with Split‑K).
    8. Compute‑sanitizer: run with --tool=memcheck, --tool=synccheck, --tool=racecheck during bring‑up. It finds OOB,
       barrier misuse, and shared‑mem races. ￼
    9. Numeric drift: If performance is fine but accuracy off, check: E8M0 decode (2^(e-127)), E2M1 LUT values (
       subnormals), and that scales broadcast per 32 elements exactly.

⸻

8) Performance knobs to match Triton on Hopper (PCIe)
   • Tile sizes: grow BLOCK_K until SMEM/regs cap occupancy; tune BLOCK_N for L2 residency on PCIe (lower bandwidth).
   • Split‑K: increase S to keep all SMs busy at small M; atomic FP32 epilogue cost is small vs compute. (This is
   standard in SOTA Hopper kernels.)  ￼
   • Prefetch distance: 1–2 stages ahead for A and B; ensure barrier pipelining overlaps dequant with WGMMA.
   • Swizzle: adopt the Hopper swizzle pattern used by Triton/vLLM for MX matmul. ￼
   • Occupancy vs. registers: use DeviceFunction.occupancy_max_active_blocks_per_multiprocessor() to pick the best
   trade‑off; then check dump_rep to ensure WGMMA emits as expected. ￼

⸻

9) Why this will let one H100‑PCIe run GPT‑OSS‑120B in MXFP4
   • With k=32 microscaling, E2M1 + E8M0 overhead is 4.25 bits/param, putting the MoE weight set under ~63 GB, like the
   Triton/vLLM path. Your fused on‑the‑fly dequant avoids the 16‑bit expansion in HBM and feeds BF16 WGMMA, which is the
   only way to hit Hopper’s tensor‑core roofline without native FP4. On PCIe H100 you’ll be somewhat bandwidth‑limited
   vs SXM, but with swizzle + Split‑K + deep pipeline, you can match the Triton Hopper structure. ￼

⸻

10) Quick answers to things you asked/flagged
    • “Does DType.fp4_e2m1 exist?” In Mojo use DType.float4_e2m1fn. That’s the correct built‑in. ￼
    • “Can we treat mxfp4 as a native tensor type for TMA?” Not on Hopper via Modular’s current TensorMapDataType
    helper; it doesn’t accept uint8 (our packed fp4), so don’t TMA the packed weights—TMA the BF16 activations, and copy
    weights/scales via a byte path; dequant in SMEM/regs. ￼
    • “Is a separate dequant kernel OK?” No. You’ll blow HBM capacity and bandwidth. That’s why Triton fuses
    dequant+GEMM on Hopper; we mirror that here. ￼

⸻

References (why these sources)
• vLLM GPT‑OSS on Hopper (exact data format, k=32, swizzle, matmul_ogs baseline): vLLM blog. ￼
• MX spec (E2M1/E8M0): OCP MX v1.0. ￼
• H100 PCIe specs (bandwidth and differences vs SXM): NVIDIA datasheet / vendor page. ￼
• No FP4 on Hopper; FP4 native on Blackwell: NVIDIA Hopper overview; NVIDIA Blackwell NVFP4 post. ￼
• Mojo/MAX APIs: GPU basics, DeviceContext/Function, SharedMemBarrier, TMA, Tensor Core async, LayoutTensor, Custom‑ops
tutorials. ￼
• Triton block‑scaled matmul (algorithm we emulate): Triton tutorial. ￼
• Compute‑sanitizer (for the GPU “dies instantly” cases): NVIDIA docs. ￼

⸻

If you want, I can translate this into a minimal bring‑up repo layout (Mojo kernel, LUT gen, host harness, PyTorch
swapper) and a shape sweep script to auto‑tune BLOCK_*/Split‑K on the Runpod H100‑PCIe VM.