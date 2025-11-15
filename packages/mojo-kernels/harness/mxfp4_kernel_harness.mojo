# -----------------------------------------------
# MXFP4 Tensor-Core Debug Harness
# -----------------------------------------------

from builtin.math import abs, max
from collections.string import StaticString
from memory import memcpy, UnsafePointer
from gpu.host import DeviceContext
from layout import Layout, LayoutTensor
from runtime.tracing import Trace, TraceLevel
from os import getenv
from python import Python, PythonObject
from sys import has_accelerator

from mxfp4_kernels import (
    _kernel_config,
    _mxfp4_matmul_cpu,
    _mxfp4_qmatmul_tensor_core,
    _mxfp4_quantize_cpu,
)


alias QK_MXFP4: Int = 32  # Keep in sync with kernels/mxfp4_kernels.mojo
alias TILE_DTYPE = DType.bfloat16  # Keep in sync with kernels/mxfp4_kernels.mojo
alias M: Int = 128
alias N: Int = 128
alias K: Int = 256
alias weight_layout = Layout.row_major(M, K)
alias q_layout = Layout.row_major(M, K // 2)
alias e_layout = Layout.row_major(M, K // QK_MXFP4)
alias b_layout = Layout.row_major(K, N)
alias y_layout = Layout.row_major(M, N)
alias TOLERANCE_ENV = StaticString("MXFP4_HARNESS_TOLERANCE")
alias SPLIT_K_ENV = StaticString("MXFP4_HARNESS_SPLIT_K")


fn _get_env_float32(name: StaticString, default: Float32) -> Float32:
    var raw = getenv(String(name), "")
    if raw.is_empty():
        return default
    try:
        var parsed = Python.float(PythonObject(raw))
        return Float32(parsed)
    except _:
        print(
            "WARNING:",
            "invalid float for",
            name,
            "using default",
            default,
            "(value =",
            raw,
            ")",
        )
        return default


fn _get_env_int(name: StaticString, default: Int) -> Int:
    var raw = getenv(String(name), "")
    if raw.is_empty():
        return default
    try:
        var parsed = Int(Python.int(PythonObject(raw)))
        return parsed
    except _:
        print(
            "WARNING:",
            "invalid integer for",
            name,
            "using default",
            default,
            "(value =",
            raw,
            ")",
        )
        return default


fn _fill_dense_weights(
    mut weights: LayoutTensor[DType.float32, weight_layout, MutAnyOrigin],
):
    for row in range(M):
        for col in range(K):
            weights[row, col] = Float32((row % 17) - (col % 11))


fn _fill_dense_activation(
    mut activations: LayoutTensor[DType.float32, b_layout, MutAnyOrigin],
):
    for row in range(K):
        for col in range(N):
            activations[row, col] = Float32((row % 7) + (col % 13)) * 0.125


fn _copy_buffer[
    dtype: DType
](
    src: UnsafePointer[Scalar[dtype]],
    mut dst: UnsafePointer[Scalar[dtype]],
    count: Int,
):
    memcpy(dest=dst, src=src, count=count)


fn main() raises:
    constrained[
        has_accelerator(), "H100 or compatible accelerator is required."
    ]()

    var tolerance: Float32 = _get_env_float32(TOLERANCE_ENV, 1e-3)
    var requested_split_k: Int = _get_env_int(SPLIT_K_ENV, 1)

    with DeviceContext(api="cpu") as cpu_ctx:
        with DeviceContext() as gpu_ctx:
            var weight_host = cpu_ctx.enqueue_create_buffer[DType.float32](
                weight_layout.size()
            )
            var q_host = cpu_ctx.enqueue_create_buffer[DType.uint8](
                q_layout.size()
            )
            var e_host = cpu_ctx.enqueue_create_buffer[DType.uint8](
                e_layout.size()
            )
            var act_host_f32 = cpu_ctx.enqueue_create_buffer[DType.float32](
                b_layout.size()
            )
            var act_host_bf16 = cpu_ctx.enqueue_create_buffer[TILE_DTYPE](
                b_layout.size()
            )
            var y_ref_host = cpu_ctx.enqueue_create_buffer[DType.float32](
                y_layout.size()
            )

            with weight_host.map_to_host() as mapped:
                var weights = LayoutTensor[DType.float32, weight_layout](mapped)
                _fill_dense_weights(weights)

            with act_host_f32.map_to_host() as mapped:
                var activations = LayoutTensor[DType.float32, b_layout](mapped)
                _fill_dense_activation(activations)

            with act_host_bf16.map_to_host() as mapped, act_host_f32.map_to_host() as src:
                var dst = LayoutTensor[TILE_DTYPE, b_layout](mapped)
                var src_tensor = LayoutTensor[DType.float32, b_layout](src)
                for row in range(K):
                    for col in range(N):
                        dst[row, col] = src_tensor[row, col].cast[TILE_DTYPE]()

            with q_host.map_to_host() as q_map, e_host.map_to_host() as e_map, weight_host.map_to_host() as w_map:
                var q_tensor = LayoutTensor[DType.uint8, q_layout](q_map)
                var e_tensor = LayoutTensor[DType.uint8, e_layout](e_map)
                var weights = LayoutTensor[DType.float32, weight_layout](w_map)
                _mxfp4_quantize_cpu(weights, q_tensor, e_tensor)

            var q_device = gpu_ctx.enqueue_create_buffer[DType.uint8](
                q_layout.size()
            )
            var e_device = gpu_ctx.enqueue_create_buffer[DType.uint8](
                e_layout.size()
            )
            var b_device = gpu_ctx.enqueue_create_buffer[TILE_DTYPE](
                b_layout.size()
            )
            var y_device = gpu_ctx.enqueue_create_buffer[DType.float32](
                y_layout.size()
            )

            with q_device.map_to_host() as mapped, q_host.map_to_host() as src:
                _copy_buffer(
                    src.unsafe_ptr(), mapped.unsafe_ptr(), q_layout.size()
                )
            with e_device.map_to_host() as mapped, e_host.map_to_host() as src:
                _copy_buffer(
                    src.unsafe_ptr(), mapped.unsafe_ptr(), e_layout.size()
                )
            with b_device.map_to_host() as mapped, act_host_bf16.map_to_host() as src:
                _copy_buffer(
                    src.unsafe_ptr(), mapped.unsafe_ptr(), b_layout.size()
                )

            var q_dev = LayoutTensor[DType.uint8, q_layout](q_device)
            var e_dev = LayoutTensor[DType.uint8, e_layout](e_device)
            var b_dev = LayoutTensor[TILE_DTYPE, b_layout](b_device)
            var y_dev = LayoutTensor[DType.float32, y_layout](y_device)

            var config = _kernel_config()
            config.split_k = requested_split_k if requested_split_k > 0 else 1

            print(
                "Running MXFP4 tensor-core harness (M=",
                M,
                ", N=",
                N,
                ", K=",
                K,
                ", split_k=",
                config.split_k,
                ", tol=",
                tolerance,
                ")",
            )

            with Trace[TraceLevel.USER, target = StaticString("gpu")](
                "mxfp4_tensor_core"
            ):
                _mxfp4_qmatmul_tensor_core(
                    gpu_ctx,
                    q_dev,
                    e_dev,
                    b_dev,
                    y_dev,
                    config,
                )

            gpu_ctx.synchronize()

            with y_ref_host.map_to_host() as mapped:
                var y_ref = LayoutTensor[DType.float32, y_layout](mapped)
                _ = y_ref.fill(0.0)
                with q_host.map_to_host() as q_map, e_host.map_to_host() as e_map, act_host_f32.map_to_host() as b_map:
                    var q_tensor = LayoutTensor[DType.uint8, q_layout](q_map)
                    var e_tensor = LayoutTensor[DType.uint8, e_layout](e_map)
                    var b_tensor = LayoutTensor[DType.float32, b_layout](b_map)
                    _mxfp4_matmul_cpu(q_tensor, e_tensor, b_tensor, y_ref)

            var max_diff: Float32 = 0.0
            var sum_diff: Float32 = 0.0
            var violations: Int = 0

            with y_device.map_to_host() as y_map, y_ref_host.map_to_host() as ref_map:
                var gpu_out = LayoutTensor[DType.float32, y_layout](y_map)
                var cpu_out = LayoutTensor[DType.float32, y_layout](ref_map)
                for row in range(M):
                    for col in range(N):
                        var diff = abs(gpu_out[row, col] - cpu_out[row, col])
                        max_diff = max(max_diff, diff)
                        sum_diff += diff
                        if diff > tolerance:
                            violations += 1

            var mean_diff = sum_diff / Float32(M * N)
            print(
                "Diff stats → max=",
                max_diff,
                " mean=",
                mean_diff,
                " violations=",
                violations,
                " tol=",
                tolerance,
            )

            if violations > 0:
                print(
                    "WARNING:",
                    violations,
                    "elements exceeded tolerance; inspect GPU output.",
                )

