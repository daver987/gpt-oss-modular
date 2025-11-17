from __future__ import annotations

from dataclasses import dataclass
from math import floor, ldexp, log2
from pathlib import Path
from typing import Literal

import numpy as np
from max.driver import CPU, Accelerator, Tensor, accelerator_count
from max.dtype import DType
from max.engine import InferenceSession
from max.graph import DeviceRef, Graph, TensorType, ops

KERNELS_DIR = (
    Path(__file__).resolve().parents[3]
    / "packages"
    / "mojo-kernels"
    / "kernels"
    / "dist"
)
QK_MXFP4 = 32


@dataclass(frozen=True)
class MXFP4Reference:
    """Reference helpers to quantize/dequantize weights in Python."""

    @staticmethod
    def fp32_to_e8m0_from_block_max(max_val: float) -> np.uint8:
        if max_val <= 0.0 or max_val < 1e-38:
            return np.uint8(0)
        e_est = floor(log2(max_val)) - 2.5850000 + 127.0
        e_clamped = min(254.0, max(1.0, e_est))
        return np.uint8(round(e_clamped))

    @staticmethod
    def e8m0_to_fp32(code: np.uint8) -> float:
        return float(ldexp(1.0, int(code) - 127))

    @staticmethod
    def unit_from_code(code: int) -> float:
        table = {
            0: 0.0,
            1: 0.5,
            2: 1.0,
            3: 1.5,
            4: 2.0,
            5: 3.0,
            6: 4.0,
            7: 6.0,
            8: -0.0,
            9: -0.5,
            10: -1.0,
            11: -1.5,
            12: -2.0,
            13: -3.0,
            14: -4.0,
            15: -6.0,
        }
        return float(table[int(code)])

    @classmethod
    def encode_mxfp4(cls, value: float, d: float) -> int:
        if d == 0.0:
            return 0
        a = value / d
        sign = 0
        if a < 0.0:
            sign = 0x8
            a = -a
        k = 0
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

    @classmethod
    def quantize(cls, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        assert weights.dtype == np.float32
        h, w = weights.shape
        assert w % QK_MXFP4 == 0
        blocks_per_row = w // QK_MXFP4
        q = np.zeros((h, w // 2), dtype=np.uint8)
        e = np.zeros((h, blocks_per_row), dtype=np.uint8)
        for r in range(h):
            for b in range(blocks_per_row):
                c0 = b * QK_MXFP4
                block = weights[r, c0 : c0 + QK_MXFP4]
                max_val = float(np.max(np.abs(block)))
                e_val = cls.fp32_to_e8m0_from_block_max(max_val)
                e[r, b] = e_val
                d = cls.e8m0_to_fp32(e_val)
                q_base = b * (QK_MXFP4 // 2)
                for j in range(QK_MXFP4 // 2):
                    v0 = float(block[j])
                    v1 = float(block[j + QK_MXFP4 // 2])
                    i0 = cls.encode_mxfp4(v0, d)
                    i1 = cls.encode_mxfp4(v1, d)
                    q[r, q_base + j] = np.uint8((i1 << 4) | (i0 & 0x0F))
        return q, e

    @classmethod
    def dequantize(cls, q: np.ndarray, e: np.ndarray) -> np.ndarray:
        h = q.shape[0]
        k = q.shape[1] * 2
        blocks_per_row = k // QK_MXFP4
        out = np.zeros((h, k), dtype=np.float32)
        for r in range(h):
            for b in range(blocks_per_row):
                d = cls.e8m0_to_fp32(e[r, b])
                q_base = b * (QK_MXFP4 // 2)
                x_base = b * QK_MXFP4
                for j in range(QK_MXFP4 // 2):
                    byte_val = int(q[r, q_base + j])
                    i0 = byte_val & 0x0F
                    i1 = byte_val >> 4
                    out[r, x_base + j] = cls.unit_from_code(i0) * d
                    out[r, x_base + j + QK_MXFP4 // 2] = (
                        cls.unit_from_code(i1) * d
                    )
        return out


def _device_from_kind(kind: Literal["cpu", "gpu"]) -> tuple[object, DeviceRef]:
    if kind == "gpu":
        if accelerator_count() == 0:
            raise RuntimeError("GPU requested but no accelerator is available")
        device = Accelerator()
    else:
        device = CPU()
    return device, DeviceRef.from_device(device)


def _as_tensor(np_array: np.ndarray, device) -> Tensor:
    tensor = Tensor.from_numpy(np_array)
    return tensor.to(device)


def run_quantize(
    weights: np.ndarray, *, device_kind: Literal["cpu", "gpu"] = "cpu"
) -> tuple[np.ndarray, np.ndarray]:
    assert weights.dtype == np.float32
    device, device_ref = _device_from_kind(device_kind)
    h, w = weights.shape
    q_type = TensorType(DType.uint8, [h, w // 2], device_ref)
    e_type = TensorType(DType.uint8, [h, w // QK_MXFP4], device_ref)
    with Graph(
        f"mxfp4_quantize_{device_kind}",
        input_types=[TensorType(DType.float32, [h, w], device_ref)],
        custom_extensions=[KERNELS_DIR],
    ) as graph:
        (inp,) = graph.inputs
        q_val, e_val = ops.custom(
            name="modular_ops::mxfp4_quantize_exq",
            device=device_ref,
            values=[inp],
            out_types=[q_type, e_type],
        )
        graph.output(q_val.tensor, e_val.tensor)
    session = InferenceSession(devices=[device])
    model = session.load(graph)
    q_tensor, e_tensor = model.execute(_as_tensor(weights, device))
    q_np = q_tensor.to(CPU()).to_numpy().astype(np.uint8, copy=False)
    e_np = e_tensor.to(CPU()).to_numpy().astype(np.uint8, copy=False)
    return q_np, e_np


def run_dequantize(
    q: np.ndarray, e: np.ndarray, *, device_kind: Literal["cpu", "gpu"] = "cpu"
) -> np.ndarray:
    assert q.dtype == np.uint8
    assert e.dtype == np.uint8
    device, device_ref = _device_from_kind(device_kind)
    h = q.shape[0]
    k = q.shape[1] * 2
    with Graph(
        f"mxfp4_dequantize_{device_kind}",
        input_types=[
            TensorType(DType.uint8, [h, q.shape[1]], device_ref),
            TensorType(DType.uint8, [h, e.shape[1]], device_ref),
        ],
        custom_extensions=[KERNELS_DIR],
    ) as graph:
        q_in, e_in = graph.inputs
        (out_val,) = ops.custom(
            name="modular_ops::mxfp4_dequantize_exq",
            device=device_ref,
            values=[q_in, e_in],
            out_types=[TensorType(DType.float32, [h, k], device_ref)],
        )
        graph.output(out_val.tensor)
    session = InferenceSession(devices=[device])
    model = session.load(graph)
    (x_tensor,) = model.execute(_as_tensor(q, device), _as_tensor(e, device))
    return x_tensor.to(CPU()).to_numpy().astype(np.float32, copy=False)


def run_matvec(
    q: np.ndarray,
    e: np.ndarray,
    x: np.ndarray,
    *,
    device_kind: Literal["cpu", "gpu"] = "cpu",
) -> np.ndarray:
    assert q.dtype == np.uint8 and e.dtype == np.uint8 and x.dtype == np.float32
    device, device_ref = _device_from_kind(device_kind)
    h = q.shape[0]
    k = q.shape[1] * 2
    with Graph(
        f"mxfp4_matvec_{device_kind}",
        input_types=[TensorType(DType.float32, [k], device_ref)],
        custom_extensions=[KERNELS_DIR],
    ) as graph:
        (x_in,) = graph.inputs
        q_const = ops.constant(q, dtype=DType.uint8, device=device_ref).tensor
        e_const = ops.constant(e, dtype=DType.uint8, device=device_ref).tensor
        (y_val,) = ops.custom(
            name="modular_ops::mxfp4_qmatvec_f32_exq",
            device=device_ref,
            values=[q_const, e_const, x_in],
            out_types=[TensorType(DType.float32, [h], device_ref)],
        )
        graph.output(y_val.tensor)
    session = InferenceSession(devices=[device])
    model = session.load(graph)
    (y_tensor,) = model.execute(_as_tensor(x, device))
    return y_tensor.to(CPU()).to_numpy().astype(np.float32, copy=False)


def run_matmul(
    q: np.ndarray,
    e: np.ndarray,
    b: np.ndarray,
    *,
    device_kind: Literal["cpu", "gpu"] = "cpu",
) -> np.ndarray:
    assert q.dtype == np.uint8 and e.dtype == np.uint8 and b.dtype == np.float32
    device, device_ref = _device_from_kind(device_kind)
    h = q.shape[0]
    k = q.shape[1] * 2
    n = b.shape[1]
    with Graph(
        f"mxfp4_matmul_{device_kind}",
        input_types=[TensorType(DType.float32, [k, n], device_ref)],
        custom_extensions=[KERNELS_DIR],
    ) as graph:
        (b_in,) = graph.inputs
        b_cast = ops.cast(b_in, DType.bfloat16)
        q_const = ops.constant(q, dtype=DType.uint8, device=device_ref).tensor
        e_const = ops.constant(e, dtype=DType.uint8, device=device_ref).tensor
        (y_val,) = ops.custom(
            name="modular_ops::mxfp4_qmatmul_exq",
            device=device_ref,
            values=[q_const, e_const, b_cast],
            out_types=[TensorType(DType.float32, [h, n], device_ref)],
        )
        graph.output(y_val.tensor)
    session = InferenceSession(devices=[device])
    model = session.load(graph)
    (y_tensor,) = model.execute(_as_tensor(b, device))
    return y_tensor.to(CPU()).to_numpy().astype(np.float32, copy=False)


def run_grouped_matmul(
    q: np.ndarray,
    e: np.ndarray,
    x: np.ndarray,
    assignments: np.ndarray,
    *,
    device_kind: Literal["cpu", "gpu"] = "cpu",
) -> np.ndarray:
    device, device_ref = _device_from_kind(device_kind)
    tokens = x.shape[0]
    in_features = x.shape[1]
    out_features = q.shape[1]
    with Graph(
        f"mxfp4_grouped_matmul_{device_kind}",
        input_types=[
            TensorType(DType.float32, [tokens, in_features], device_ref)
        ],
        custom_extensions=[KERNELS_DIR],
    ) as graph:
        (hidden_in,) = graph.inputs
        q_const = ops.constant(q, dtype=DType.uint8, device=device_ref).tensor
        e_const = ops.constant(e, dtype=DType.uint8, device=device_ref).tensor
        assign_const = ops.constant(
            assignments.astype(np.int32), dtype=DType.int32, device=device_ref
        ).tensor
        (out,) = ops.custom(
            name="modular_ops::mxfp4_grouped_matmul_f32_exq",
            device=device_ref,
            values=[hidden_in, q_const, e_const, assign_const],
            out_types=[
                TensorType(DType.float32, [tokens, out_features], device_ref)
            ],
        )
        graph.output(out.tensor)
    session = InferenceSession(devices=[device])
    model = session.load(graph)
    (result,) = model.execute(_as_tensor(x, device))
    return result.to(CPU()).to_numpy().astype(np.float32, copy=False)
