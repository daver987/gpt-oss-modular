from __future__ import annotations

import os
from collections import defaultdict
from typing import Any, Dict

import numpy as np
from max.dtype import DType as MaxDType
from max.graph.weights import WeightData, Weights
from max.pipelines.architectures.gpt_oss.weight_adapters import (
    GPT_OSS_SAFETENSOR_MAP,
)

PREPACK_SWIZZLE_ENV = "GPTOSS_MXFP4_PREPACK_SWIZZLE"


def _map_weight_name(name: str) -> str:
    mapped = name
    for before, after in GPT_OSS_SAFETENSOR_MAP.items():
        mapped = mapped.replace(before, after)
    if mapped.endswith("_blocks"):
        mapped = f"{mapped[: -len('_blocks')]}.weight.blocks"
    elif mapped.endswith("_scales"):
        mapped = f"{mapped[: -len('_scales')]}.weight.scales"
    return mapped


def _as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return value
    if hasattr(value, "to_numpy"):
        tensor = value
        orig_dtype = getattr(tensor, "dtype", None)
        try:
            return np.asarray(tensor.to_numpy())
        except RuntimeError:
            cast = tensor.view(MaxDType.int32)
            arr = np.asarray(cast.to_numpy())
            if orig_dtype == MaxDType.uint8:
                return arr.view(np.uint8)
            return arr
    if hasattr(value, "numpy"):
        return np.asarray(value.numpy())
    return np.asarray(value)


def _convert_blocks_to_qe(
    blocks: np.ndarray, scales: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    blocks_np = np.asarray(blocks, dtype=np.uint8)
    scales_np = np.asarray(scales, dtype=np.uint8)
    if blocks_np.shape[-1] != 16:
        raise ValueError(
            "Expected MXFP4 blocks to have trailing dimension 16, got"
            f" {blocks_np.shape}."
        )
    prefix = blocks_np.shape[:-2]
    group = blocks_np.shape[-2]
    bytes_per_group = blocks_np.shape[-1]
    q = blocks_np.reshape(*prefix, group * bytes_per_group)
    e = scales_np.reshape(*prefix, group)
    return q, e


def _swizzle_last_axis(
    tensor: np.ndarray, *, chunk: int, xor_shift: int
) -> np.ndarray:
    """
    Apply Hopper-style 128B swizzle along the last axis.

    Args:
        tensor: Input array with packed MXFP4 data.
        chunk: Number of entries per swizzle chunk (64 for weights, 8 for scales).
        xor_shift: Bit shift applied to the row-modulated xor term.

    Returns:
        A contiguous array with the last axis reordered.
    """

    if tensor.size == 0:
        return np.ascontiguousarray(tensor)

    cols = tensor.shape[-1]
    if cols < chunk:
        return np.ascontiguousarray(tensor)

    mask = chunk - 1
    full = (cols // chunk) * chunk
    if full == 0:
        return np.ascontiguousarray(tensor)

    if tensor.ndim == 1:
        reshaped = tensor.reshape(1, 1, cols)
    elif tensor.ndim == 2:
        reshaped = tensor.reshape(1, tensor.shape[0], cols)
    else:
        reshaped = tensor.reshape(-1, tensor.shape[-2], cols)

    swizzled = np.empty_like(reshaped)
    base = np.arange(full, dtype=np.int32)

    for group in range(reshaped.shape[0]):
        for row in range(reshaped.shape[1]):
            src = reshaped[group, row]
            dst = swizzled[group, row]
            row_phase = (row & 0x7) << xor_shift
            perm = (base & ~mask) | ((base & mask) ^ row_phase)
            dst[:full] = src[perm]
            if full != cols:
                dst[full:] = src[full:]

    return swizzled.reshape(tensor.shape)


def convert_safetensor_state_dict(
    state_dict: Dict[str, Weights], **kwargs: object
) -> Dict[str, WeightData]:
    """
    Convert GPT-OSS MXFP4 safetensor weights to MAX format.

    This handles the standard safetensor layout as well as MXFP4 quantized
    weights emitted as ``*.blocks`` and ``*.scales`` pairs. The latter are
    converted into ``.q`` and ``.e`` tensors containing packed codes and
    per-block exponents respectively.
    """

    def _should_swizzle() -> bool:
        override = kwargs.get("prepack_hopper_swizzle")
        if isinstance(override, bool):
            return override
        env_flag = os.getenv(PREPACK_SWIZZLE_ENV)
        return env_flag == "1"

    new_state: Dict[str, WeightData] = {}
    pending_mxfp4: dict[str, dict[str, np.ndarray]] = defaultdict(dict)
    prepack_swizzle = _should_swizzle()

    for weight_name, accessor in state_dict.items():
        mapped_name = _map_weight_name(weight_name)
        weight_data = accessor.data()
        value = _as_numpy(weight_data.data)

        if mapped_name.endswith(".blocks"):
            base = mapped_name[: -len(".blocks")]
            pending_mxfp4[base]["blocks"] = value
            continue
        if mapped_name.endswith(".scales"):
            base = mapped_name[: -len(".scales")]
            pending_mxfp4[base]["scales"] = value
            continue

        new_state[mapped_name] = weight_data

    for base, tensors in pending_mxfp4.items():
        if "blocks" not in tensors or "scales" not in tensors:
            raise ValueError(
                f"Incomplete MXFP4 tensor for '{base}': found"
                f" {list(tensors.keys())}"
            )
        q, e = _convert_blocks_to_qe(tensors["blocks"], tensors["scales"])
        if prepack_swizzle:
            q = _swizzle_last_axis(q, chunk=64, xor_shift=3)
            e = _swizzle_last_axis(e, chunk=8, xor_shift=0)
        new_state[f"{base}.q"] = WeightData.from_numpy(
            np.ascontiguousarray(q, dtype=np.uint8), f"{base}.q"
        )
        new_state[f"{base}.e"] = WeightData.from_numpy(
            np.ascontiguousarray(e, dtype=np.uint8), f"{base}.e"
        )

    return new_state
