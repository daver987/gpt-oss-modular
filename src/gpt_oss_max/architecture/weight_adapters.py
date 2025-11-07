from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict

import numpy as np
from max.driver import CPU as MaxCPU
from max.dtype import DType as MaxDType
from max.graph.weights import WeightData, Weights

from max.pipelines.architectures.gpt_oss.weight_adapters import (
    GPT_OSS_SAFETENSOR_MAP,
)


def _map_weight_name(name: str) -> str:
    mapped = name
    for before, after in GPT_OSS_SAFETENSOR_MAP.items():
        mapped = mapped.replace(before, after)
    if mapped.endswith("_blocks"):
        mapped = f"{mapped[:-len('_blocks')]}.weight.blocks"
    elif mapped.endswith("_scales"):
        mapped = f"{mapped[:-len('_scales')]}.weight.scales"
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
            cast = tensor.to(dtype=MaxDType.int32, device=MaxCPU())
            arr = np.asarray(cast.to_numpy())
            if orig_dtype == MaxDType.uint8:
                return arr.astype(np.uint8)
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
            f"Expected MXFP4 blocks to have trailing dimension 16, got {blocks_np.shape}."
        )
    prefix = blocks_np.shape[:-2]
    group = blocks_np.shape[-2]
    bytes_per_group = blocks_np.shape[-1]
    q = blocks_np.reshape(*prefix, group * bytes_per_group)
    e = scales_np.reshape(*prefix, group)
    return q, e


def convert_safetensor_state_dict(
    state_dict: Dict[str, Weights], **_: object
) -> Dict[str, WeightData]:
    """
    Convert GPT-OSS MXFP4 safetensor weights to MAX format.

    This handles the standard safetensor layout as well as MXFP4 quantized
    weights emitted as ``*.blocks`` and ``*.scales`` pairs. The latter are
    converted into ``.q`` and ``.e`` tensors containing packed codes and
    per-block exponents respectively.
    """

    new_state: Dict[str, WeightData] = {}
    pending_mxfp4: dict[str, dict[str, np.ndarray]] = defaultdict(dict)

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
                f"Incomplete MXFP4 tensor for '{base}': found {list(tensors.keys())}"
            )
        q, e = _convert_blocks_to_qe(tensors["blocks"], tensors["scales"])
        new_state[f"{base}.q"] = WeightData.from_numpy(
            np.ascontiguousarray(q, dtype=np.uint8), f"{base}.q"
        )
        new_state[f"{base}.e"] = WeightData.from_numpy(
            np.ascontiguousarray(e, dtype=np.uint8), f"{base}.e"
        )

    return new_state
