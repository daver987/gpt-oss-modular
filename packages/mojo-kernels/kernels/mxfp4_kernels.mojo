# -----------------------------------------------
# MXFP4 Quantization + Fused-Dequant Kernels
# -----------------------------------------------
from math import floor, log2, ldexp
import compiler
from layout import Layout
from layout.layout_tensor import LayoutTensor
from layout.tensor_core_async import (
    TensorCoreAsync,
    tile_layout_k_major,
    warpgroup_fence,
    wgmma_c_layout,
)
from layout.runtime_layout import RuntimeLayout
from layout.tma_async import (
    SharedMemBarrier,
    TMATensorTile,
    _tma_desc_tile_layout,
    create_tma_tile,
)
from tensor import InputTensor, OutputTensor
from runtime.asyncrt import DeviceContext, DeviceContextPtr
from gpu import block_idx, thread_idx, block_dim, lane_id, warp_id, WARP_SIZE
from gpu.sync import barrier
from gpu.host.nvidia.tma import TensorMapSwizzle
from memory import AddressSpace, stack_allocation
from os.atomic import Atomic, Consistency
from sys import env_get_bool, env_get_int, align_of, size_of
from utils.index import Index, IndexList

alias QK_MXFP4 = 32
alias BLOCK_TOKENS: Int = 32
alias BLOCK_OUT: Int = 32
alias THREADS_TOKENS: Int = 32
alias THREADS_OUT: Int = 4
alias BLOCK_QM: Int = 16
alias BLOCK_QN: Int = 16
alias BLOCK_QK: Int = 64
alias TILE_DTYPE = DType.bfloat16

alias DEFAULT_BLOCK_M: Int = env_get_int["GPTOSS_MXFP4_BLOCK_M", 128]()
alias DEFAULT_BLOCK_N: Int = env_get_int["GPTOSS_MXFP4_BLOCK_N", 128]()
alias DEFAULT_BLOCK_K: Int = env_get_int["GPTOSS_MXFP4_BLOCK_K", 64]()
alias DEFAULT_SPLIT_K: Int = env_get_int["GPTOSS_MXFP4_SPLIT_K", 1]()
alias DEFAULT_PIPELINE_STAGES: Int = env_get_int[
    "GPTOSS_MXFP4_PIPELINE_STAGES", 2
]()
alias DEFAULT_DISABLE_WGMMA: Bool = env_get_bool[
    "GPTOSS_MXFP4_DISABLE_WGMMA", False
]()
alias PREPACK_SWIZZLE_ENABLED: Bool = env_get_bool[
    "GPTOSS_MXFP4_PREPACK_SWIZZLE", False
]()
alias TC_BLOCK_M: Int = DEFAULT_BLOCK_M if DEFAULT_BLOCK_M > 0 else 128
alias TC_BLOCK_N: Int = DEFAULT_BLOCK_N if DEFAULT_BLOCK_N > 0 else 128
alias TC_BLOCK_K: Int = DEFAULT_BLOCK_K if DEFAULT_BLOCK_K > 0 else 64
alias TC_WGMMA_SHAPE = Index(64, 64, 32)
alias TC_WGMMA_M: Int = TC_WGMMA_SHAPE[0]
alias TC_WGMMA_N: Int = TC_WGMMA_SHAPE[1]
alias TC_WGMMA_K: Int = TC_WGMMA_SHAPE[2]
alias WEIGHT_TILE_LAYOUT = tile_layout_k_major[
    TILE_DTYPE, TC_BLOCK_M, TC_BLOCK_K
]()
alias ACT_TILE_LAYOUT = tile_layout_k_major[
    TILE_DTYPE, TC_BLOCK_N, TC_BLOCK_K
]()
alias C_TILE_LAYOUT = Layout.row_major(TC_BLOCK_M, TC_BLOCK_N)
alias MXFP4_SWIZZLE_Q_CHUNK: Int = 64
alias MXFP4_SWIZZLE_Q_SHIFT: Int = 3
alias MXFP4_SWIZZLE_E_CHUNK: Int = 8
alias MXFP4_SWIZZLE_E_SHIFT: Int = 0
alias ZERO_BLOCK_ROWS: Int = 32
alias ZERO_BLOCK_COLS: Int = 32
alias ACT_TILE_SHAPE = Index(TC_BLOCK_N, TC_BLOCK_K)
alias ACT_TMA_DESC_LAYOUT = _tma_desc_tile_layout[
    TILE_DTYPE,
    2,
    ACT_TILE_SHAPE,
    True,
    TensorMapSwizzle.SWIZZLE_128B,
]()
alias ACT_TILE_BYTES: Int = ACT_TILE_LAYOUT.size() * size_of[TILE_DTYPE]()

alias MXFP4_LUT = SIMD[DType.float32, 16,](
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
)

# MXFP4 layout (per OCP MX spec):
# - Groups of 32 FP4(E2M1) elements share one E8M0 (power-of-two) scale byte.
# - Two FP4 codes are packed per byte; the lower nibble stores the lower-numbered
#   element, the upper nibble stores the upper element. Kernels must decode in
#   that order to match checkpoint serialization.
# - Scales are stored alongside the packed tensor so kernels can stream
#   decode without materialising BF16 weights in HBM.


struct KernelConfig:
    var block_m: Int
    var block_n: Int
    var block_k: Int
    var split_k: Int
    var stages: Int
    var disable_wgmma: Bool

    fn __init__(
        out self,
        block_m: Int,
        block_n: Int,
        block_k: Int,
        split_k: Int,
        stages: Int,
        disable_wgmma: Bool,
    ):
        self.block_m = block_m
        self.block_n = block_n
        self.block_k = block_k
        self.split_k = split_k
        self.stages = stages
        self.disable_wgmma = disable_wgmma

    fn can_use_tensor_core(self) -> Bool:
        return not self.disable_wgmma


fn _kernel_config() -> KernelConfig:
    var split_k = DEFAULT_SPLIT_K if DEFAULT_SPLIT_K > 0 else 1
    var stages = DEFAULT_PIPELINE_STAGES if DEFAULT_PIPELINE_STAGES > 0 else 2
    return KernelConfig(
        block_m=DEFAULT_BLOCK_M if DEFAULT_BLOCK_M > 0 else BLOCK_QM,
        block_n=DEFAULT_BLOCK_N if DEFAULT_BLOCK_N > 0 else BLOCK_QN,
        block_k=DEFAULT_BLOCK_K if DEFAULT_BLOCK_K > 0 else BLOCK_QK,
        split_k=split_k,
        stages=stages,
        disable_wgmma=DEFAULT_DISABLE_WGMMA,
    )


fn min_int(a: Int, b: Int) -> Int:
    if a < b:
        return a
    return b


fn max_int(a: Int, b: Int) -> Int:
    if a > b:
        return a
    return b


fn clamp_f32(x: Float32, lo: Float32, hi: Float32) -> Float32:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


fn ceil_div(a: Int, b: Int) -> Int:
    return (a + b - 1) // b


fn e8m0_to_fp32(e: UInt8) -> Float32:
    if e == 0:
        return 0.0
    return ldexp(Float32(1.0), Int(e) - 127)


fn fp32_to_e8m0_from_block_max(max_val: Float32) -> UInt8:
    if max_val <= 0.0:
        return 0
    if max_val < 1e-38:
        return 0
    var scaled = max_val / 6.0
    if scaled <= 0.0:
        return 0
    var e_est: Float32 = floor(log2(scaled)) + 127.0
    return UInt8(clamp_f32(e_est, 1.0, 254.0))


fn unit_from_code(code: UInt8) -> Float32:
    return MXFP4_LUT[Int(code)]


fn decode_byte_pair(byte_val: UInt8, scale: Float32) -> SIMD[DType.float32, 2]:
    return SIMD[DType.float32, 2](
        unit_from_code(byte_val & UInt8(0x0F)) * scale,
        unit_from_code(byte_val >> 4) * scale,
    )


fn decode_byte_pair_bf16(
    byte_val: UInt8, scale: Float32
) -> SIMD[TILE_DTYPE, 2]:
    var pair = decode_byte_pair(byte_val, scale)
    return SIMD[TILE_DTYPE, 2](
        pair[0].cast[TILE_DTYPE](), pair[1].cast[TILE_DTYPE]()
    )


fn _maybe_swizzled_index(
    idx: Int, row: Int, chunk: Int, xor_shift: Int, total: Int
) -> Int:
    if not PREPACK_SWIZZLE_ENABLED:
        return idx
    if chunk <= 0 or chunk & (chunk - 1) != 0:
        return idx
    if total <= 0:
        return idx
    var full = (total // chunk) * chunk
    if idx < 0 or idx >= full:
        return idx
    var mask = chunk - 1
    var phase = (row & 0x7) << xor_shift
    return (idx & ~mask) | ((idx & mask) ^ phase)


fn _mxfp4_value_or_zero(
    Q: LayoutTensor,
    E: LayoutTensor,
    row: Int,
    global_k: Int,
) -> Float32:
    alias rows = Q.shape[0]()
    if row < 0 or row >= rows or global_k < 0:
        return 0.0
    alias packed_cols = Q.shape[1]()
    alias total_k = packed_cols * 2
    if global_k >= total_k:
        return 0.0
    var block_idx = global_k // QK_MXFP4
    alias num_scale_blocks = E.shape[1]()
    if block_idx >= num_scale_blocks:
        return 0.0
    var scale: Float32 = e8m0_to_fp32(E[row, block_idx].cast[DType.uint8]()[0])
    var q_base = block_idx * (QK_MXFP4 // 2)
    var byte_offset = global_k % QK_MXFP4
    var packed: UInt8 = Q[row, q_base + byte_offset // 2].cast[DType.uint8]()[0]
    var nibble: UInt8 = packed >> 4 if (
        byte_offset & 1
    ) == 1 else packed & UInt8(0x0F)
    return unit_from_code(nibble) * scale


fn _fill_weight_tile(
    Q: LayoutTensor,
    E: LayoutTensor,
    mut tile: LayoutTensor[
        TILE_DTYPE,
        WEIGHT_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ],
    row_offset: Int,
    k_offset: Int,
    max_rows: Int,
    max_k: Int,
):
    alias tile_elems = TC_BLOCK_M * TC_BLOCK_K
    var linear_tid = Int(thread_idx.x)
    var stride = Int(block_dim.x)
    var total_q_cols = Q.shape[1]()
    var total_e_cols = E.shape[1]()
    var zero_idx = linear_tid
    while zero_idx < tile_elems:
        var zr = zero_idx // TC_BLOCK_K
        var zc = zero_idx - zr * TC_BLOCK_K
        if zr < TC_BLOCK_M and zc < TC_BLOCK_K:
            tile[zr, zc] = 0
        zero_idx += stride
    var rows_in_tile = max_int(0, min_int(TC_BLOCK_M, max_rows - row_offset))
    if rows_in_tile == 0:
        return
    var valid_cols = max_int(0, min_int(TC_BLOCK_K, max_k - k_offset))
    if valid_cols == 0:
        return
    alias entries_per_block = QK_MXFP4 // 2
    var pairs_per_row = ceil_div(valid_cols, 2)
    var work_items = rows_in_tile * pairs_per_row
    var idx = linear_tid
    while idx < work_items:
        var local_row = idx // pairs_per_row
        var pair_idx = idx - local_row * pairs_per_row
        var global_row = row_offset + local_row
        var global_k = k_offset + pair_idx * 2
        var within_block = global_k % QK_MXFP4
        var block_idx = global_k // QK_MXFP4
        var byte_index = within_block // 2
        var scale: Float32 = 0.0
        if (
            global_row < max_rows
            and block_idx < total_e_cols
            and block_idx >= 0
        ):
            var scale_idx = _maybe_swizzled_index(
                block_idx,
                global_row,
                MXFP4_SWIZZLE_E_CHUNK,
                MXFP4_SWIZZLE_E_SHIFT,
                total_e_cols,
            )
            scale = e8m0_to_fp32(
                E[global_row, scale_idx].cast[DType.uint8]()[0]
            )
        var packed: UInt8 = 0
        var packed_col = block_idx * entries_per_block + byte_index
        if (
            global_row < Q.shape[0]()
            and packed_col >= 0
            and packed_col < total_q_cols
        ):
            var src_col = _maybe_swizzled_index(
                packed_col,
                global_row,
                MXFP4_SWIZZLE_Q_CHUNK,
                MXFP4_SWIZZLE_Q_SHIFT,
                total_q_cols,
            )
            packed = Q[global_row, src_col].cast[DType.uint8]()[0]
        var decoded = decode_byte_pair_bf16(packed, scale)
        var col0 = pair_idx * 2
        if global_row < max_rows and global_k < max_k and col0 < TC_BLOCK_K:
            tile[local_row, col0] = decoded[0]
        if (
            global_row < max_rows
            and (global_k + 1) < max_k
            and (col0 + 1) < TC_BLOCK_K
        ):
            tile[local_row, col0 + 1] = decoded[1]
        idx += stride


fn _fill_activation_tile(
    B: LayoutTensor,
    mut tile: LayoutTensor[
        TILE_DTYPE,
        ACT_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ],
    col_offset: Int,
    k_offset: Int,
    max_cols: Int,
    max_k: Int,
):
    var linear_tid = Int(thread_idx.x)
    var stride = Int(block_dim.x)
    alias tile_elems = TC_BLOCK_N * TC_BLOCK_K
    var zero_idx = linear_tid
    while zero_idx < tile_elems:
        var zr = zero_idx // TC_BLOCK_K
        var zc = zero_idx - zr * TC_BLOCK_K
        if zr < TC_BLOCK_N and zc < TC_BLOCK_K:
            tile[zr, zc] = 0
        zero_idx += stride
    var cols_in_tile = max_int(0, min_int(TC_BLOCK_N, max_cols - col_offset))
    var rows_in_tile = max_int(0, min_int(TC_BLOCK_K, max_k - k_offset))
    if cols_in_tile == 0 or rows_in_tile == 0:
        return
    var total_items = cols_in_tile * rows_in_tile
    var idx = linear_tid
    while idx < total_items:
        var local_col = idx // rows_in_tile
        var local_k = idx - local_col * rows_in_tile
        var global_col = col_offset + local_col
        var global_k = k_offset + local_k
        var value: Float32 = 0.0
        if global_col < max_cols and global_k < max_k:
            value = B[global_k, global_col].cast[DType.float32]()[0]
        tile[local_col, local_k] = value.cast[TILE_DTYPE]()
        idx += stride


fn _store_accum_to_shared(
    accum: LayoutTensor[
        DType.float32,
        Layout.row_major(
            (TC_BLOCK_M // TC_WGMMA_M) * (TC_BLOCK_N // TC_WGMMA_N),
            (TC_WGMMA_M * TC_WGMMA_N) // 128,
        ),
        MutAnyOrigin,
        address_space = AddressSpace.LOCAL,
    ],
    mut dest: LayoutTensor[
        DType.float32,
        C_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ],
):
    alias c_layouts = wgmma_c_layout[
        TC_WGMMA_M,
        TC_WGMMA_N,
        dest.layout,
    ]()
    alias tv_tile_to_idx_const = c_layouts[2]
    alias tv_to_idx = tv_tile_to_idx_const[0]
    alias tile_to_idx = tv_tile_to_idx_const[1]
    alias t_to_idx_const = tv_to_idx[0]
    alias v_to_idx = tv_to_idx[1]
    var t_to_idx = RuntimeLayout[t_to_idx_const]()
    var t_idx = t_to_idx(Int(thread_idx.x))
    var accum_vec2 = accum.vectorize[1, 2]()
    alias T = accum_vec2.element_type
    var dest_ptr = dest.ptr.offset(t_idx)

    @parameter
    for mma_id in range(tile_to_idx.size()):
        alias mma_idx = tile_to_idx(mma_id)

        @parameter
        for local_idx_v2 in range(accum_vec2.layout[1].size()):
            alias local_idx = local_idx_v2 * 2
            alias v_idx = v_to_idx(local_idx)
            alias c_idx = v_idx + mma_idx
            var casted_vec = accum_vec2[mma_id, local_idx_v2]
            dest_ptr.offset(c_idx).store[alignment = align_of[T]()](casted_vec)


fn _store_shared_tile_to_output[
    out_dtype: DType,
](
    shared_tile: LayoutTensor[
        DType.float32,
        C_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ],
    mut Y: LayoutTensor[out_dtype],
    row_offset: Int,
    col_offset: Int,
):
    var linear_tid = Int(thread_idx.x)
    var stride = Int(block_dim.x)
    alias total = TC_BLOCK_M * TC_BLOCK_N
    var idx = linear_tid
    while idx < total:
        var local_row = idx // TC_BLOCK_N
        var local_col = idx - local_row * TC_BLOCK_N
        var global_row = row_offset + local_row
        var global_col = col_offset + local_col
        if global_row < Y.shape[0]() and global_col < Y.shape[1]():
            var value = shared_tile[local_row, local_col]
            Y[global_row, global_col] = value.cast[out_dtype]()
        idx += stride


fn _atomic_add_shared_tile_to_output(
    shared_tile: LayoutTensor[
        DType.float32,
        C_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ],
    mut Y: LayoutTensor[
        DType.float32,
        address_space = AddressSpace.GENERIC, **_,
    ],
    row_offset: Int,
    col_offset: Int,
):
    alias tile_elems = TC_BLOCK_M * TC_BLOCK_N
    var linear_tid = Int(thread_idx.x)
    var stride = Int(block_dim.x)
    while linear_tid < tile_elems:
        var local_row = linear_tid // TC_BLOCK_N
        var local_col = linear_tid - local_row * TC_BLOCK_N
        var global_row = row_offset + local_row
        var global_col = col_offset + local_col
        if global_row < Y.shape[0]() and global_col < Y.shape[1]():
            var idx = IndexList[2](global_row, global_col)
            var linear_idx = Int(Y.runtime_layout(idx))
            var dst_ptr = Y.ptr.offset(linear_idx)
            var value = shared_tile[local_row, local_col].cast[DType.float32]()[
                0
            ]
            Atomic.fetch_add[ordering = Consistency.ACQUIRE_RELEASE](
                dst_ptr, value
            )
        linear_tid += stride


fn encode_mxfp4(val: Float32, d: Float32) -> UInt8:
    if d == 0.0:
        return 0
    var a = val / d
    var sign: UInt8 = 0
    if a < 0.0:
        sign = 0x8
        a = -a
    var k: UInt8 = 0
    if a >= 0.25:
        k = 1
    if a >= 0.75:
        k = 2
    if a >= 1.25:
        k = 3
    if a >= 1.75:
        k = 4
    if a >= 2.5:
        k = 5
    if a >= 3.5:
        k = 6
    if a >= 5.0:
        k = 7
    return sign | k


# -----------------------------------------------------------------------------
# QUANTIZE: X[H,W] -> Q[H,W/2] + E[H,W/32]
# -----------------------------------------------------------------------------
@compiler.register("modular_ops::mxfp4_quantize_exq")
struct MXFP4QuantizeEXQ:
    @staticmethod
    fn execute[
        in_dtype: DType, rank: Int, target: StaticString
    ](
        out_q: OutputTensor[dtype = DType.uint8, rank=rank],
        out_e: OutputTensor[dtype = DType.uint8, rank=rank],
        x: InputTensor[dtype=in_dtype, rank=rank],
        ctx: DeviceContextPtr,
    ) raises:
        constrained[rank == 2, "rank must be 2"]()
        constrained[in_dtype == DType.float32, "quantize expects float32 input"]()
        var X = x.to_layout_tensor()
        var Q = out_q.to_layout_tensor()
        var E = out_e.to_layout_tensor()
        alias W = X.shape[1]()
        constrained[W % QK_MXFP4 == 0, "W must be divisible by 32"]()

        @parameter
        if target == "cpu":
            _mxfp4_quantize_cpu(X, Q, E)
        else:
            raise Error("mxfp4_quantize: GPU target not yet implemented")


fn _mxfp4_quantize_cpu(
    X: LayoutTensor, mut Q: LayoutTensor, mut E: LayoutTensor
):
    alias H = X.shape[0]()
    alias W = X.shape[1]()
    var blocks_per_row = W // QK_MXFP4
    alias XW = X.element_layout.size()
    alias QW = Q.element_layout.size()
    alias EW = E.element_layout.size()
    for r in range(H):
        for b in range(blocks_per_row):
            var c0 = b * QK_MXFP4
            var m: Float32 = 0.0
            for j in range(QK_MXFP4):
                var f: Float32 = X[r, c0 + j].cast[DType.float32]()[0]
                var af = f if f >= 0.0 else -f
                if af > m:
                    m = af
            var e: UInt8 = fp32_to_e8m0_from_block_max(m)
            E[r, b] = e.cast[E.dtype]()
            var d: Float32 = e8m0_to_fp32(e)
            var q_base = b * (QK_MXFP4 // 2)
            for j in range(QK_MXFP4 // 2):
                var v0: Float32 = X[r, c0 + j].cast[DType.float32]()[0]
                var v1: Float32 = X[r, c0 + j + QK_MXFP4 // 2].cast[
                    DType.float32
                ]()[0]
                var i0: UInt8 = encode_mxfp4(v0, d)
                var i1: UInt8 = encode_mxfp4(v1, d)
                var packed: UInt8 = (UInt8(i1) << 4) | (i0 & 0x0F)
                Q[r, q_base + j] = packed.cast[Q.dtype]()


# GPU quantize path temporarily disabled pending port.

# def _mxfp4_quantize_gpu removed pending GPU port.


# -----------------------------------------------------------------------------
# DEQUANTIZE: (Q,E) -> X
# -----------------------------------------------------------------------------
@compiler.register("modular_ops::mxfp4_dequantize_exq")
struct MXFP4DequantizeEXQ:
    @staticmethod
    fn execute[
        out_dtype: DType, rank: Int, target: StaticString
    ](
        out_x: OutputTensor[dtype=out_dtype, rank=rank],
        q: InputTensor[dtype = DType.uint8, rank=rank],
        e: InputTensor[dtype = DType.uint8, rank=rank],
        ctx: DeviceContextPtr,
    ) raises:
        constrained[rank == 2, "rank must be 2"]()
        constrained[out_dtype == DType.float32, "dequantize outputs float32"]()
        var Q = q.to_layout_tensor()
        var E = e.to_layout_tensor()
        var X = out_x.to_layout_tensor()
        alias W = X.shape[1]()
        constrained[W % QK_MXFP4 == 0, "W must be divisible by 32"]()

        @parameter
        if target == "cpu":
            _mxfp4_dequantize_cpu(Q, E, X)
        else:
            raise Error("mxfp4_dequantize: GPU target not yet implemented")


fn _mxfp4_dequantize_cpu(Q: LayoutTensor, E: LayoutTensor, mut X: LayoutTensor):
    alias H = X.shape[0]()
    alias W = X.shape[1]()
    var blocks_per_row = W // QK_MXFP4
    alias XD = X.dtype
    alias XW = X.element_layout.size()
    alias QW = Q.element_layout.size()
    alias EW = E.element_layout.size()
    for r in range(H):
        for b in range(blocks_per_row):
            var c0 = b * QK_MXFP4
            var e_lane0: UInt8 = E[r, b].cast[DType.uint8]()[0]
            var d: Float32 = e8m0_to_fp32(e_lane0)
            var q_base = b * (QK_MXFP4 // 2)
            for j in range(QK_MXFP4 // 2):
                var byte_val0: UInt8 = Q[r, q_base + j].cast[DType.uint8]()[0]
                var i0: UInt8 = byte_val0 & UInt8(0x0F)
                var i1: UInt8 = byte_val0 >> 4
                var v0c = (unit_from_code(i0) * d).cast[XD]()
                var v1c = (unit_from_code(i1) * d).cast[XD]()
                X[r, c0 + j] = v0c
                X[r, c0 + j + QK_MXFP4 // 2] = v1c


# fn _mxfp4_dequantize_kernel temporarily disabled pending GPU port.

# def _mxfp4_dequantize_gpu removed pending GPU port.


# -----------------------------------------------------------------------------
# FUSED QMATVEC: (Q[H,W/2],E[H,W/32]) · x[W] -> y[H]
# -----------------------------------------------------------------------------
@compiler.register("modular_ops::mxfp4_qmatvec_f32_exq")
struct MXFP4QMatVecF32EXQ:
    @staticmethod
    fn execute[
        in_dtype: DType, rank_q: Int, rank_e: Int, target: StaticString
    ](
        out_y: OutputTensor[dtype = DType.float32, rank=1],
        q: InputTensor[dtype = DType.uint8, rank=rank_q],
        e: InputTensor[dtype = DType.uint8, rank=rank_e],
        x: InputTensor[dtype=in_dtype, rank=1],
        ctx: DeviceContextPtr,
    ) raises:
        constrained[in_dtype == DType.float32, "x must be float32"]()
        var Q = q.to_layout_tensor()
        var E = e.to_layout_tensor()
        var Xv = x.to_layout_tensor()
        var Y = out_y.to_layout_tensor()

        @parameter
        if target == "cpu":
            _mxfp4_matvec_cpu(Q, E, Xv, Y)
        else:
            raise Error("mxfp4_matvec: GPU target not yet implemented")


fn _mxfp4_matvec_cpu(
    Q: LayoutTensor, E: LayoutTensor, Xv: LayoutTensor, mut Y: LayoutTensor
):
    alias H = Q.shape[0]()
    alias W2 = Q.shape[1]()
    var W = W2 * 2
    var blocks = W // QK_MXFP4
    for r in range(H):
        var acc: Float32 = 0.0
        for b in range(blocks):
            var d: Float32 = e8m0_to_fp32(E[r, b].cast[DType.uint8]()[0])
            var q_base = b * (QK_MXFP4 // 2)
            var x_base = b * QK_MXFP4
            for j in range(QK_MXFP4 // 2):
                var byte0: UInt8 = Q[r, q_base + j].cast[DType.uint8]()[0]
                var pair = decode_byte_pair(byte0, d)
                var v0 = pair[0]
                var v1 = pair[1]
                var x0: Float32 = Xv[x_base + j].cast[DType.float32]()[0]
                var x1: Float32 = Xv[x_base + j + QK_MXFP4 // 2].cast[
                    DType.float32
                ]()[0]
                acc += v0 * x0 + v1 * x1
        Y[r] = acc.cast[Y.dtype]()


# Tiled GPU matvec: stage x in shared, dequant on the fly.
# fn _mxfp4_matvec_kernel temporarily disabled pending GPU port.

# def _mxfp4_matvec_gpu removed pending GPU port.


# -----------------------------------------------------------------------------
# FUSED QMATMUL: (Q[A=H,K/2],E[H,K/32]) × B[K,N] → Y[H,N], float32 accum
# -----------------------------------------------------------------------------
@compiler.register("modular_ops::mxfp4_qmatmul_exq")
struct MXFP4QMatMulEXQ:
    @staticmethod
    fn execute[
        out_dtype: DType,
        in_dtype: DType,
        rank_q: Int,
        rank_e: Int,
        target: StaticString,
    ](
        out_y: OutputTensor[dtype=out_dtype, rank=2],
        q: InputTensor[dtype = DType.uint8, rank=rank_q],
        e: InputTensor[dtype = DType.uint8, rank=rank_e],
        b: InputTensor[dtype=in_dtype, rank=2],
        ctx: DeviceContextPtr,
    ) raises:
        constrained[in_dtype == TILE_DTYPE, "B must be bfloat16 for tensor-core path"]()
        constrained[out_dtype == DType.float32 or out_dtype == TILE_DTYPE, "Y must be bf16 or float32"]()
        var Q = q.to_layout_tensor()
        var E = e.to_layout_tensor()
        var B = b.to_layout_tensor()
        var Y = out_y.to_layout_tensor()
        # Dim checks
        alias H = Q.shape[0]()
        alias K2 = Q.shape[1]()
        alias K = K2 * 2
        constrained[B.shape[0]() == K, "K mismatch"]()
        constrained[Y.shape[0]() == H, "H mismatch"]()
        constrained[Y.shape[1]() == B.shape[1](), "N mismatch"]()

        @parameter
        if target == "cpu":
            _mxfp4_matmul_cpu(Q, E, B, Y)
        else:
            var dev = ctx.get_device_context()
            _mxfp4_qmatmul_gpu(dev, Q, E, B, Y)


fn _mxfp4_matmul_cpu(
    Q: LayoutTensor, E: LayoutTensor, B: LayoutTensor, mut Y: LayoutTensor
):
    alias H = Q.shape[0]()
    alias K2 = Q.shape[1]()
    alias K = K2 * 2
    alias N = B.shape[1]()
    var blks = K // QK_MXFP4
    for m in range(H):
        for n in range(N):
            var acc: Float32 = 0.0
            for b in range(blks):
                var d: Float32 = e8m0_to_fp32(E[m, b].cast[DType.uint8]()[0])
                var q_base = b * (QK_MXFP4 // 2)
                var k_base = b * QK_MXFP4
                for j in range(QK_MXFP4 // 2):
                    var byte0: UInt8 = Q[m, q_base + j].cast[DType.uint8]()[0]
                    var pair = decode_byte_pair(byte0, d)
                    var v0: Float32 = pair[0]
                    var v1: Float32 = pair[1]
                    var b0: Float32 = B[k_base + j, n].cast[DType.float32]()[0]
                    var b1: Float32 = B[k_base + j + QK_MXFP4 // 2, n].cast[
                        DType.float32
                    ]()[0]
                    acc += v0 * b0 + v1 * b1
            Y[m, n] = acc.cast[Y.dtype]()


fn _mxfp4_qmatmul_kernel[
    q_dtype: DType,
    q_layout: Layout,
    e_dtype: DType,
    e_layout: Layout,
    b_dtype: DType,
    b_layout: Layout,
    out_dtype: DType,
    y_layout: Layout,
](
    Q: LayoutTensor[q_dtype, q_layout, **_],
    E: LayoutTensor[e_dtype, e_layout, **_],
    B: LayoutTensor[b_dtype, b_layout, **_],
    mut Y: LayoutTensor[out_dtype, y_layout, **_],
) raises:
    alias entries_per_block = QK_MXFP4 // 2
    alias groups_per_iter = BLOCK_QK // QK_MXFP4
    var num_blocks = Q.shape[1]() // entries_per_block
    var row_tile = Int(block_idx.x) * BLOCK_QM
    var col_tile = Int(block_idx.y) * BLOCK_QN
    var local_row = Int(thread_idx.x)
    var local_col = Int(thread_idx.y)
    var global_row = row_tile + local_row
    var global_col = col_tile + local_col

    var q_tile = LayoutTensor[
        TILE_DTYPE,
        Layout.row_major(BLOCK_QM, BLOCK_QK),
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
    ].stack_allocation()
    var b_tile = LayoutTensor[
        TILE_DTYPE,
        Layout.row_major(BLOCK_QK, BLOCK_QN),
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
    ].stack_allocation()

    var acc: Float32 = 0.0
    var block_iter = 0
    while block_iter < num_blocks:
        var groups = min_int(groups_per_iter, num_blocks - block_iter)
        var tile_k = groups * QK_MXFP4
        var global_k_base = block_iter * QK_MXFP4

        # Dequantize weights (Q/E) into shared memory
        var row_loader = local_row
        while row_loader < BLOCK_QM:
            var target_row = row_tile + row_loader
            if target_row < Q.shape[0]():
                var g = 0
                while g < groups:
                    var block_idx = block_iter + g
                    var scale: Float32 = e8m0_to_fp32(
                        E[target_row, block_idx].cast[DType.uint8]()[0]
                    )
                    var q_base = block_idx * entries_per_block
                    var byte_idx = local_col
                    while byte_idx < entries_per_block:
                        if byte_idx < entries_per_block:
                            var byte0: UInt8 = Q[
                                target_row, q_base + byte_idx
                            ].cast[DType.uint8]()[0]
                            var pair = decode_byte_pair(byte0, scale)
                            var col_base = g * QK_MXFP4 + byte_idx
                            q_tile[row_loader, col_base] = pair[0].cast[
                                TILE_DTYPE
                            ]()
                            q_tile[
                                row_loader, col_base + entries_per_block
                            ] = pair[1].cast[TILE_DTYPE]()
                        byte_idx += BLOCK_QN
                    g += 1
            row_loader += BLOCK_QM

        # Load dense activation tile into shared memory
        var k_loader = local_row
        while k_loader < tile_k:
            var global_k = global_k_base + k_loader
            var b_val = Float32(0.0)
            if global_k < B.shape[0]() and global_col < B.shape[1]():
                b_val = B[global_k, global_col].cast[DType.float32]()[0]
            b_tile[k_loader, local_col] = b_val.cast[TILE_DTYPE]()
            k_loader += BLOCK_QM

        barrier()

        if global_row < Y.shape[0]() and global_col < Y.shape[1]():
            var kk = 0
            while kk < tile_k:
                var q_val: Float32 = q_tile[local_row, kk].cast[
                    DType.float32
                ]()[0]
                var b_val: Float32 = b_tile[kk, local_col].cast[
                    DType.float32
                ]()[0]
                acc += q_val * b_val
                kk += 1
        barrier()

        block_iter += groups

    if global_row < Y.shape[0]() and global_col < Y.shape[1]():
        Y[global_row, global_col] = acc.cast[out_dtype]()


fn _mxfp4_qmatmul_gpu(
    ctx: DeviceContext,
    Q: LayoutTensor,
    E: LayoutTensor,
    B: LayoutTensor,
    mut Y: LayoutTensor,
) raises:
    var config = _kernel_config()
    if config.can_use_tensor_core():
        _mxfp4_qmatmul_tensor_core(ctx, Q, E, B, Y, config)
    else:
        _mxfp4_qmatmul_fma(ctx, Q, E, B, Y)


fn _mxfp4_qmatmul_fma(
    ctx: DeviceContext,
    Q: LayoutTensor,
    E: LayoutTensor,
    B: LayoutTensor,
    mut Y: LayoutTensor,
) raises:
    var grid_x = ceil_div(Y.shape[0](), BLOCK_QM)
    var grid_y = ceil_div(Y.shape[1](), BLOCK_QN)
    alias fma_kernel = _mxfp4_qmatmul_kernel[
        Q.dtype,
        Q.layout,
        E.dtype,
        E.layout,
        B.dtype,
        B.layout,
        Y.dtype,
        Y.layout,
    ]
    ctx.enqueue_function_checked[fma_kernel, fma_kernel](
        Q,
        E,
        B,
        Y,
        grid_dim=(grid_x, grid_y),
        block_dim=(BLOCK_QM, BLOCK_QN),
    )


fn _zero_output_kernel[
    dtype: DType,
    y_layout: Layout,
](mut Y: LayoutTensor[dtype, y_layout, **_], M: Int, N: Int,) raises:
    var row = Int(block_idx.y) * ZERO_BLOCK_ROWS + Int(thread_idx.y)
    var col = Int(block_idx.x) * ZERO_BLOCK_COLS + Int(thread_idx.x)
    if row < M and col < N:
        Y[row, col] = 0


fn _mxfp4_qmatmul_tensor_core(
    ctx: DeviceContext,
    Q: LayoutTensor,
    E: LayoutTensor,
    B: LayoutTensor,
    mut Y: LayoutTensor,
    config: KernelConfig,
) raises:
    alias M = Y.shape[0]()
    alias N = Y.shape[1]()
    alias K = B.shape[0]()
    if M % TC_BLOCK_M != 0 or N % TC_BLOCK_N != 0 or K % TC_BLOCK_K != 0:
        _mxfp4_qmatmul_fma(ctx, Q, E, B, Y)
        return

    var split_k = config.split_k if config.split_k > 0 else 1
    if split_k > 1 and Y.dtype != DType.float32:
        raise Error(
            "mxfp4_qmatmul: split-k reduction requires float32 output buffer"
        )

    var grid_x = ceil_div(N, TC_BLOCK_N)
    var grid_y = ceil_div(M, TC_BLOCK_M)
    if split_k > 1:
        var zero_grid_x = ceil_div(N, ZERO_BLOCK_COLS)
        var zero_grid_y = ceil_div(M, ZERO_BLOCK_ROWS)
        alias zero_kernel = _zero_output_kernel[Y.dtype, Y.layout]
        ctx.enqueue_function_checked[zero_kernel, zero_kernel](
            Y,
            M,
            N,
            grid_dim=(zero_grid_x, zero_grid_y),
            block_dim=(ZERO_BLOCK_COLS, ZERO_BLOCK_ROWS),
        )
    var b_tma_tile = create_tma_tile[
        ACT_TILE_SHAPE,
        is_k_major=True,
        swizzle_mode = TensorMapSwizzle.SWIZZLE_128B,
    ](ctx, B)
    alias tensor_core_kernel = _mxfp4_tensor_core_kernel[
        Q.dtype,
        Q.layout,
        E.dtype,
        E.layout,
        B.dtype,
        B.layout,
        Y.dtype,
        Y.layout,
    ]
    ctx.enqueue_function_checked[tensor_core_kernel, tensor_core_kernel](
        Q,
        E,
        B,
        Y,
        M,
        N,
        K,
        config.stages,
        split_k,
        b_tma_tile,
        grid_dim=(grid_x, grid_y, split_k),
        block_dim=(WARP_SIZE * 4),
    )


fn _mxfp4_tensor_core_kernel[
    q_dtype: DType,
    q_layout: Layout,
    e_dtype: DType,
    e_layout: Layout,
    b_dtype: DType,
    b_layout: Layout,
    out_dtype: DType,
    y_layout: Layout,
](
    Q: LayoutTensor[q_dtype, q_layout, **_],
    E: LayoutTensor[e_dtype, e_layout, **_],
    B: LayoutTensor[b_dtype, b_layout, **_],
    mut Y: LayoutTensor[out_dtype, y_layout, **_],
    M: Int,
    N: Int,
    K: Int,
    pipeline_stages: Int,
    split_k: Int,
    b_tma_tile: TMATensorTile[
        TILE_DTYPE,
        ACT_TILE_LAYOUT,
        ACT_TMA_DESC_LAYOUT,
        True,
    ],
) raises:
    alias NUM_M_MMAS = TC_BLOCK_M // TC_WGMMA_M
    alias NUM_N_MMAS = TC_BLOCK_N // TC_WGMMA_N
    alias ACCUM_LAYOUT = Layout.row_major(
        NUM_M_MMAS * NUM_N_MMAS,
        (TC_WGMMA_M * TC_WGMMA_N) // 128,
    )
    alias A_TILE_LAYOUT = tile_layout_k_major[
        TILE_DTYPE, TC_BLOCK_M, TC_BLOCK_K
    ]()
    alias B_TILE_LAYOUT = tile_layout_k_major[
        TILE_DTYPE, TC_BLOCK_N, TC_BLOCK_K
    ]()

    var row_tile = Int(block_idx.y)
    var col_tile = Int(block_idx.x)
    var split_tile_idx = Int(block_idx.z)
    var row_offset = row_tile * TC_BLOCK_M
    var col_offset = col_tile * TC_BLOCK_N
    var split_count = max_int(1, split_k)
    var requires_split_accum = split_count > 1

    var a_tile0 = LayoutTensor[
        TILE_DTYPE,
        WEIGHT_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ].stack_allocation()
    var a_tile1 = LayoutTensor[
        TILE_DTYPE,
        WEIGHT_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ].stack_allocation()
    var b_tile0 = LayoutTensor[
        TILE_DTYPE,
        ACT_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ].stack_allocation()
    var b_tile1 = LayoutTensor[
        TILE_DTYPE,
        ACT_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ].stack_allocation()

    var c_accum = LayoutTensor[
        DType.float32,
        ACCUM_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.LOCAL,
    ].stack_allocation()
    _ = c_accum.fill(0.0)

    var wgmma_op = TensorCoreAsync[
        DType.float32,
        TILE_DTYPE,
        TILE_DTYPE,
        TC_WGMMA_SHAPE,
        a_swizzle = TensorMapSwizzle.SWIZZLE_128B,
        b_swizzle = TensorMapSwizzle.SWIZZLE_128B,
        transpose_b=True,
    ]()

    var c_shared = LayoutTensor[
        DType.float32,
        C_TILE_LAYOUT,
        MutAnyOrigin,
        address_space = AddressSpace.SHARED,
        alignment=128,
    ].stack_allocation()

    var tma_barriers = stack_allocation[
        2,
        SharedMemBarrier,
        address_space = AddressSpace.SHARED,
        alignment=8,
    ]()
    if thread_idx.x == 0:
        tma_barriers[0].init()
        tma_barriers[1].init()
    barrier()
    var tma_phase0: UInt32 = 0
    var tma_phase1: UInt32 = 0

    fn fill_tiles(buffer_idx: Int, tile_index: Int):
        var k_offset = tile_index * TC_BLOCK_K
        var a_tile_ref = a_tile0 if buffer_idx == 0 else a_tile1
        var b_tile_ref = b_tile0 if buffer_idx == 0 else b_tile1
        _fill_weight_tile(Q, E, a_tile_ref, row_offset, k_offset, M, K)
        if thread_idx.x == 0:
            tma_barriers[buffer_idx].expect_bytes(ACT_TILE_BYTES)
            b_tma_tile.async_copy(
                b_tile_ref,
                tma_barriers[buffer_idx],
                (UInt64(k_offset), UInt64(col_offset)),
            )
        barrier()
        if buffer_idx == 0:
            tma_barriers[0].wait(tma_phase0)
            tma_phase0 ^= 1
        else:
            tma_barriers[1].wait(tma_phase1)
            tma_phase1 ^= 1
        barrier()

    var total_k_tiles = ceil_div(K, TC_BLOCK_K)
    if total_k_tiles == 0:
        return
    var stage_budget = pipeline_stages if pipeline_stages > 0 else 2
    var pipeline_limit = max_int(1, min_int(stage_budget, 2))
    var tiles_per_split = ceil_div(total_k_tiles, split_count)
    var tile_start = split_tile_idx * tiles_per_split
    var tile_end = min_int(total_k_tiles, tile_start + tiles_per_split)
    if tile_start >= tile_end:
        return
    var split_tile_count = tile_end - tile_start
    var prefetched = min_int(split_tile_count, pipeline_limit)

    var next_tile_to_fill = tile_start
    while next_tile_to_fill < tile_start + prefetched:
        fill_tiles((next_tile_to_fill - tile_start) % 2, next_tile_to_fill)
        next_tile_to_fill += 1

    var processed_tiles = 0
    var current_tile = tile_start
    while processed_tiles < split_tile_count:
        var buffer_idx = (current_tile - tile_start) % 2
        var a_tile_ref = a_tile0 if buffer_idx == 0 else a_tile1
        var b_tile_ref = b_tile0 if buffer_idx == 0 else b_tile1

        warpgroup_fence(c_accum)
        wgmma_op.arrive()
        wgmma_op.wgmma(a_tile_ref, b_tile_ref, c_accum)
        wgmma_op.commit_group()
        warpgroup_fence(c_accum)
        wgmma_op.wait_group()

        barrier()
        processed_tiles += 1
        current_tile += 1

        if next_tile_to_fill < tile_end:
            fill_tiles((next_tile_to_fill - tile_start) % 2, next_tile_to_fill)
            next_tile_to_fill += 1

    _store_accum_to_shared(c_accum, c_shared)
    barrier()
    if requires_split_accum:

        @parameter
        if out_dtype == DType.float32:
            _atomic_add_shared_tile_to_output(
                c_shared, Y, row_offset, col_offset
            )
        else:
            raise Error("mxfp4_qmatmul: split-k writes require float32 output")
    else:
        _store_shared_tile_to_output[out_dtype](
            c_shared, Y, row_offset, col_offset
        )


# GPU tiled: BMxBN block of Y, tile B into shared, dequant Q on the fly.
# fn _mxfp4_matmul_kernel temporarily disabled pending GPU port.

# def _mxfp4_matmul_gpu removed pending GPU port.

# -----------------------------------------------------------------------------
# GROUPED MATMUL (RAGGED) WITH MXFP4 WEIGHTS
# -----------------------------------------------------------------------------


fn _mxfp4_grouped_matmul_cpu(
    hidden: LayoutTensor,
    Q: LayoutTensor,
    E: LayoutTensor,
    assignments: LayoutTensor,
    mut Y: LayoutTensor,
) raises:
    alias tokens = hidden.shape[0]()
    alias out_features = Y.shape[1]()
    alias packed_width = Q.shape[2]()
    var hidden_width = hidden.shape[1]()
    if hidden_width != packed_width * 2:
        raise Error(
            "mxfp4_grouped_matmul: hidden width ",
            hidden_width,
            " does not match packed weights (",
            packed_width * 2,
            ")",
        )
    alias entries_per_block = QK_MXFP4 // 2
    var num_blocks = packed_width // entries_per_block
    for t in range(tokens):
        var expert_idx_raw = assignments[t].cast[DType.int32]()[0]
        if expert_idx_raw < 0 or expert_idx_raw >= Int(Q.shape[0]()):
            raise Error(
                "mxfp4_grouped_matmul: assignment index ",
                expert_idx_raw,
                " is outside valid expert range [0, ",
                Q.shape[0]() - 1,
                "]",
            )
        var expert_idx = Int(expert_idx_raw)
        for m in range(out_features):
            var acc: Float32 = 0.0
            for block in range(num_blocks):
                var scale: Float32 = e8m0_to_fp32(
                    E[expert_idx, m, block].cast[DType.uint8]()[0]
                )
                var q_base = block * entries_per_block
                var hidden_base = block * QK_MXFP4
                for j in range(entries_per_block):
                    var byte0: UInt8 = Q[expert_idx, m, q_base + j].cast[
                        DType.uint8
                    ]()[0]
                    var idx0 = hidden_base + j
                    var idx1 = idx0 + entries_per_block
                    var x0: Float32 = hidden[t, idx0].cast[DType.float32]()[0]
                    var x1: Float32 = hidden[t, idx1].cast[DType.float32]()[0]
                    var pair = decode_byte_pair(byte0, scale)
                    var v0 = pair[0]
                    var v1 = pair[1]
                    acc += v0 * x0 + v1 * x1
            Y[t, m] = acc.cast[Y.dtype]()


fn _mxfp4_grouped_matmul_kernel[
    hidden_dtype: DType,
    hidden_layout: Layout,
    q_dtype: DType,
    q_layout: Layout,
    e_dtype: DType,
    e_layout: Layout,
    assignments_dtype: DType,
    assignments_layout: Layout,
    out_dtype: DType,
    y_layout: Layout,
](
    hidden: LayoutTensor[hidden_dtype, hidden_layout, **_],
    Q: LayoutTensor[q_dtype, q_layout, **_],
    E: LayoutTensor[e_dtype, e_layout, **_],
    assignments: LayoutTensor[
        assignments_dtype,
        assignments_layout, **_,
    ],
    mut Y: LayoutTensor[out_dtype, y_layout, **_],
) raises:
    var token_tile = Int(block_idx.x) * BLOCK_TOKENS
    var out_tile = Int(block_idx.y) * BLOCK_OUT
    var packed_width = Q.shape[2]()
    var hidden_width = hidden.shape[1]()
    if hidden_width != packed_width * 2:
        raise Error(
            "mxfp4_grouped_matmul: hidden width ",
            hidden_width,
            " does not match packed weights (",
            packed_width * 2,
            ")",
        )
    alias entries_per_block = QK_MXFP4 // 2
    var num_blocks = packed_width // entries_per_block

    var token_idx = token_tile + Int(thread_idx.x)
    while token_idx < token_tile + BLOCK_TOKENS:
        if token_idx >= hidden.shape[0]():
            break
        var expert_idx_raw = assignments[token_idx].cast[DType.int32]()[0]
        if expert_idx_raw < 0 or expert_idx_raw >= Int(Q.shape[0]()):
            raise Error(
                "mxfp4_grouped_matmul: assignment index ",
                expert_idx_raw,
                " is outside valid expert range [0, ",
                Q.shape[0]() - 1,
                "]",
            )
        var expert_idx = Int(expert_idx_raw)

        var out_idx = out_tile + Int(thread_idx.y)
        while out_idx < out_tile + BLOCK_OUT:
            if out_idx >= Y.shape[1]():
                break
            var acc: Float32 = 0.0
            for block in range(num_blocks):
                var scale: Float32 = e8m0_to_fp32(
                    E[expert_idx, out_idx, block].cast[DType.uint8]()[0]
                )
                var q_base = block * entries_per_block
                var hidden_base = block * QK_MXFP4
                for j in range(entries_per_block):
                    var byte0: UInt8 = Q[expert_idx, out_idx, q_base + j].cast[
                        DType.uint8
                    ]()[0]
                    var idx0 = hidden_base + j
                    var idx1 = idx0 + entries_per_block
                    var x0: Float32 = hidden[token_idx, idx0].cast[
                        DType.float32
                    ]()[0]
                    var x1: Float32 = hidden[token_idx, idx1].cast[
                        DType.float32
                    ]()[0]
                    var pair = decode_byte_pair(byte0, scale)
                    var v0 = pair[0]
                    var v1 = pair[1]
                    acc += v0 * x0 + v1 * x1
            Y[token_idx, out_idx] = acc.cast[out_dtype]()
            out_idx += Int(block_dim.y)
        token_idx += Int(block_dim.x)


fn _mxfp4_grouped_matmul_gpu(
    ctx: DeviceContext,
    hidden: LayoutTensor,
    Q: LayoutTensor,
    E: LayoutTensor,
    assignments: LayoutTensor,
    mut Y: LayoutTensor,
) raises:
    var config = _kernel_config()
    if config.can_use_tensor_core():
        _mxfp4_grouped_matmul_tensor_core(
            ctx, hidden, Q, E, assignments, Y, config
        )
    else:
        _mxfp4_grouped_matmul_fma(ctx, hidden, Q, E, assignments, Y)


fn _mxfp4_grouped_matmul_fma(
    ctx: DeviceContext,
    hidden: LayoutTensor,
    Q: LayoutTensor,
    E: LayoutTensor,
    assignments: LayoutTensor,
    mut Y: LayoutTensor,
) raises:
    var grid_x = ceil_div(hidden.shape[0](), BLOCK_TOKENS)
    var grid_y = ceil_div(Y.shape[1](), BLOCK_OUT)
    alias grouped_kernel = _mxfp4_grouped_matmul_kernel[
        hidden.dtype,
        hidden.layout,
        Q.dtype,
        Q.layout,
        E.dtype,
        E.layout,
        assignments.dtype,
        assignments.layout,
        Y.dtype,
        Y.layout,
    ]
    ctx.enqueue_function_checked[grouped_kernel, grouped_kernel](
        hidden,
        Q,
        E,
        assignments,
        Y,
        grid_dim=(grid_x, grid_y),
        block_dim=(THREADS_TOKENS, THREADS_OUT),
    )


fn _mxfp4_grouped_matmul_tensor_core(
    ctx: DeviceContext,
    hidden: LayoutTensor,
    Q: LayoutTensor,
    E: LayoutTensor,
    assignments: LayoutTensor,
    mut Y: LayoutTensor,
    config: KernelConfig,
) raises:
    _mxfp4_grouped_matmul_fma(ctx, hidden, Q, E, assignments, Y)


@compiler.register("modular_ops::mxfp4_grouped_matmul_f32_exq")
struct MXFP4GroupedMatMulF32EXQ:
    @staticmethod
    fn execute[
        out_dtype: DType,
        in_dtype: DType,
        target: StaticString,
    ](
        out_y: OutputTensor[dtype=out_dtype, rank=2],
        hidden: InputTensor[dtype=in_dtype, rank=2],
        q: InputTensor[dtype = DType.uint8, rank=3],
        e: InputTensor[dtype = DType.uint8, rank=3],
        assignments: InputTensor[dtype = DType.int32, rank=1],
        ctx: DeviceContextPtr,
    ) raises:
        var hidden_lt = hidden.to_layout_tensor()
        var q_lt = q.to_layout_tensor()
        var e_lt = e.to_layout_tensor()
        var assignments_lt = assignments.to_layout_tensor()
        var out_lt = out_y.to_layout_tensor()

        @parameter
        if target == "cpu":
            _mxfp4_grouped_matmul_cpu(
                hidden_lt, q_lt, e_lt, assignments_lt, out_lt
            )
        else:
            var dev = ctx.get_device_context()
            _mxfp4_grouped_matmul_gpu(
                dev, hidden_lt, q_lt, e_lt, assignments_lt, out_lt
            )
