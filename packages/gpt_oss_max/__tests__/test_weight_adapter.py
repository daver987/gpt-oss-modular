from __future__ import annotations

import numpy as np
import pytest

try:  # pragma: no cover - optional dependency
    from max.graph.weights import WeightData
except ImportError:
    pytest.skip(
        "MAX SDK is required for weight adapter tests.",
        allow_module_level=True,
    )

try:
    from packages.gpt_oss_max.src.architecture import weight_adapters
except ImportError as exc:  # pragma: no cover - optional dependency
    pytest.skip(
        f"gpt_oss_max architecture modules require MAX SDK: {exc}",
        allow_module_level=True,
    )


class _DummyWeight:
    def __init__(self, arr: np.ndarray, name: str) -> None:
        self._data = WeightData.from_numpy(arr, name)

    def data(self) -> WeightData:
        return self._data


def test_convert_safetensor_state_dict_converts_mxfp4_blocks() -> None:
    blocks = np.arange(2 * 4 * 16, dtype=np.uint8).reshape(2, 4, 16)
    scales = np.ones((2, 4), dtype=np.uint8) * 150

    state = {
        "model.layers.0.mlp.experts.down_proj.weight.blocks": _DummyWeight(
            blocks, "down.blocks"
        ),
        "model.layers.0.mlp.experts.down_proj.weight.scales": _DummyWeight(
            scales, "down.scales"
        ),
        "lm_head.weight": _DummyWeight(
            np.ones((4, 4), dtype=np.float32), "lm_head.weight"
        ),
    }

    converted = weight_adapters.convert_safetensor_state_dict(state)

    q_key = "language_model.layers.0.mlp.experts.down_proj.weight.q"
    e_key = "language_model.layers.0.mlp.experts.down_proj.weight.e"

    assert q_key in converted
    assert e_key in converted

    q_data = np.asarray(converted[q_key].data)
    e_data = np.asarray(converted[e_key].data)

    assert q_data.shape == (2, 64)
    assert e_data.shape == (2, 4)
    assert converted["language_model.lm_head.weight"].dtype.name == "float32"


def test_convert_safetensor_state_dict_swizzle_changes_layout() -> None:
    blocks = np.arange(2 * 8 * 16, dtype=np.uint8).reshape(2, 8, 16)
    scales = np.arange(2 * 8, dtype=np.uint8).reshape(2, 8)

    state = {
        "model.layers.0.mlp.experts.down_proj.weight.blocks": _DummyWeight(
            blocks, "down.blocks"
        ),
        "model.layers.0.mlp.experts.down_proj.weight.scales": _DummyWeight(
            scales, "down.scales"
        ),
    }

    base = weight_adapters.convert_safetensor_state_dict(state)
    swizzled = weight_adapters.convert_safetensor_state_dict(
        state, prepack_hopper_swizzle=True
    )

    q_key = "language_model.layers.0.mlp.experts.down_proj.weight.q"
    e_key = "language_model.layers.0.mlp.experts.down_proj.weight.e"

    assert q_key in base and q_key in swizzled
    assert e_key in base and e_key in swizzled
    assert not np.array_equal(
        np.asarray(base[q_key].data), np.asarray(swizzled[q_key].data)
    )
    assert not np.array_equal(
        np.asarray(base[e_key].data), np.asarray(swizzled[e_key].data)
    )
