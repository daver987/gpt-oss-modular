# -----------------------------------------------
# MXFP4 Quantization + Fused-Dequant Kernels
# -----------------------------------------------
from math import floor, log2, ldexp
import compiler
from layout.layout_tensor import LayoutTensor
from tensor import InputTensor, OutputTensor
from runtime.asyncrt import DeviceContext, DeviceContextPtr
from gpu import block_idx, thread_idx, block_dim

alias QK_MXFP4: Int = 32
alias BLOCK_TOKENS: Int = 32
alias BLOCK_OUT: Int = 32
alias THREADS_TOKENS: Int = 32
alias THREADS_OUT: Int = 4


@always_inline
fn min_int(a: Int, b: Int) -> Int:
    if a < b:
        return a
    return b


@always_inline
fn max_int(a: Int, b: Int) -> Int:
    if a > b:
        return a
    return b


@always_inline
fn clamp_f32(x: Float32, lo: Float32, hi: Float32) -> Float32:
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x


@always_inline
fn ceil_div(a: Int, b: Int) -> Int:
    return (a + b - 1) // b


@always_inline
fn e8m0_to_fp32(e: UInt8) -> Float32:
    return ldexp(Float32(1.0), Int(e) - 127)


@always_inline
fn fp32_to_e8m0_from_block_max(max_val: Float32) -> UInt8:
    if max_val <= 0.0:
        return 0
    if max_val < 1e-38:
        return 0
    var e_est: Float32 = floor(log2(max_val)) - 2.5850000 + 127.0
    return UInt8(clamp_f32(e_est, 1.0, 254.0))


@always_inline
fn unit_from_code(code: UInt8) -> Float32:
    var c: Int = Int(code)
    if c == 0:
        return 0.0
    elif c == 1:
        return 0.5
    elif c == 2:
        return 1.0
    elif c == 3:
        return 1.5
    elif c == 4:
        return 2.0
    elif c == 5:
        return 3.0
    elif c == 6:
        return 4.0
    elif c == 7:
        return 6.0
    elif c == 8:
        return -0.0
    elif c == 9:
        return -0.5
    elif c == 10:
        return -1.0
    elif c == 11:
        return -1.5
    elif c == 12:
        return -2.0
    elif c == 13:
        return -3.0
    elif c == 14:
        return -4.0
    else:
        return -6.0


@always_inline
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
        constrained[
            in_dtype == DType.float32, "quantize expects float32 input"
        ]()
        var X = x.to_layout_tensor()
        var Q = out_q.to_layout_tensor()
        var E = out_e.to_layout_tensor()
        alias W = X.shape[1]()
        constrained[W % QK_MXFP4 == 0, "W must be divisible by 32"]()

        @parameter
        if target == "cpu":
            _mxfp4_quantize_cpu(X, Q, E)
        else:
            _mxfp4_quantize_cpu(X, Q, E)  # TODO: GPU path pending port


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
            _mxfp4_dequantize_cpu(Q, E, X)  # TODO: GPU path pending port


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
            _mxfp4_matvec_cpu(Q, E, Xv, Y)  # TODO: GPU path pending port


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
                var i0: UInt8 = byte0 & UInt8(0x0F)
                var i1: UInt8 = byte0 >> 4
                var v0 = unit_from_code(i0) * d
                var v1 = unit_from_code(i1) * d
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
@compiler.register("modular_ops::mxfp4_qmatmul_f32_exq")
struct MXFP4QMatMulF32EXQ:
    @staticmethod
    fn execute[
        in_dtype: DType, rank_q: Int, rank_e: Int, target: StaticString
    ](
        out_y: OutputTensor[dtype = DType.float32, rank=2],
        q: InputTensor[dtype = DType.uint8, rank=rank_q],
        e: InputTensor[dtype = DType.uint8, rank=rank_e],
        b: InputTensor[dtype=in_dtype, rank=2],
        ctx: DeviceContextPtr,
    ) raises:
        constrained[in_dtype == DType.float32, "B must be float32"]()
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
            _mxfp4_matmul_cpu(Q, E, B, Y)  # TODO: GPU path pending port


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
                    var i0: UInt8 = byte0 & UInt8(0x0F)
                    var i1: UInt8 = byte0 >> 4
                    var v0: Float32 = unit_from_code(i0) * d
                    var v1: Float32 = unit_from_code(i1) * d
                    var b0: Float32 = B[k_base + j, n].cast[DType.float32]()[0]
                    var b1: Float32 = B[k_base + j + QK_MXFP4 // 2, n].cast[
                        DType.float32
                    ]()[0]
                    acc += v0 * b0 + v1 * b1
            Y[m, n] = acc.cast[Y.dtype]()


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
                    var v0 = unit_from_code(byte0 & UInt8(0x0F)) * scale
                    var v1 = unit_from_code(byte0 >> 4) * scale
                    acc += v0 * x0 + v1 * x1
            Y[t, m] = acc.cast[Y.dtype]()


fn _mxfp4_grouped_matmul_kernel[
    hidden_dtype: DType,
    q_dtype: DType,
    e_dtype: DType,
    out_dtype: DType,
](
    hidden: LayoutTensor[hidden_dtype],
    Q: LayoutTensor[q_dtype],
    E: LayoutTensor[e_dtype],
    assignments: LayoutTensor,
    mut Y: LayoutTensor[out_dtype],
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
                    var v0 = unit_from_code(byte0 & UInt8(0x0F)) * scale
                    var v1 = unit_from_code(byte0 >> 4) * scale
                    acc += v0 * x0 + v1 * x1
            if token_tile == 0 and out_tile == 0 and block_idx.z == 0:
                print(
                    "mxfp4_tile debug tok=",
                    token_idx,
                    "out=",
                    out_idx,
                    "packed_width=",
                    packed_width,
                    "num_blocks=",
                    num_blocks,
                )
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
    var grid_x = ceil_div(hidden.shape[0](), BLOCK_TOKENS)
    var grid_y = ceil_div(Y.shape[1](), BLOCK_OUT)
    ctx.enqueue_function[
        _mxfp4_grouped_matmul_kernel[hidden.dtype, Q.dtype, E.dtype, Y.dtype]
    ](
        hidden,
        Q,
        E,
        assignments,
        Y,
        grid_dim=(grid_x, grid_y),
        block_dim=(THREADS_TOKENS, THREADS_OUT),
    )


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
