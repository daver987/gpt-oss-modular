from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import os

import numpy as np
import pytest

if os.getenv("GPTOSS_RUN_MAX_TESTS") != "1":  # pragma: no cover
    pytest.skip(
        "Set GPTOSS_RUN_MAX_TESTS=1 to enable MAX MoE integration tests.",
        allow_module_level=True,
    )

try:  # pragma: no cover - optional dependency
    from max.driver import CPU, Tensor  # noqa: E402
    from max.dtype import DType  # noqa: E402
    from max.engine import InferenceSession  # noqa: E402
    from max.graph import DeviceRef, Graph, TensorType, ops  # noqa: E402
except ImportError:
    pytest.skip(
        "MAX SDK is required for MXFP4 kernel tests.",
        allow_module_level=True,
    )

try:
    from packages.gpt_oss_max.src.architecture.moe import (
        GptOssMoE,
    )  # noqa: E402
    from packages.gpt_oss_max.testing import (  # noqa: E402
        MXFP4Reference,
        QK_MXFP4,
        run_grouped_matmul,
    )
except ImportError as exc:  # pragma: no cover - optional dependency
    pytest.skip(
        f"gpt_oss_max MXFP4 modules require MAX SDK: {exc}",
        allow_module_level=True,
    )

KERNELS_DIR = (
    Path(__file__).resolve().parents[3]
    / "packages"
    / "mojo-kernels"
    / "kernels"
    / "dist"
)


def _make_config(
    *,
    hidden_size: int,
    moe_dim: int,
    num_experts: int,
    dtype: DType,
) -> SimpleNamespace:
    return SimpleNamespace(
        devices=[DeviceRef.CPU()],
        hidden_size=hidden_size,
        intermediate_size=moe_dim,
        num_local_experts=num_experts,
        num_experts_per_tok=1,
        dtype=dtype,
    )


def test_moe_grouped_matmul_matches_reference() -> None:
    rng = np.random.default_rng(0)
    hidden_dim = 32
    moe_dim = 32
    num_experts = 2
    tokens = 6

    config = _make_config(
        hidden_size=hidden_dim,
        moe_dim=moe_dim,
        num_experts=num_experts,
        dtype=DType.float32,
    )

    moe = GptOssMoE(config)

    gate_q = np.zeros(
        (num_experts, 2 * moe_dim, hidden_dim // 2), dtype=np.uint8
    )
    gate_e = np.zeros(
        (num_experts, 2 * moe_dim, hidden_dim // QK_MXFP4), dtype=np.uint8
    )
    gate_up_weight = np.zeros(
        (num_experts, 2 * moe_dim, hidden_dim), dtype=np.float32
    )
    for expert in range(num_experts):
        raw = rng.standard_normal((2 * moe_dim, hidden_dim)).astype(np.float32)
        q, e = MXFP4Reference.quantize(raw)
        gate_q[expert] = q
        gate_e[expert] = e
        gate_up_weight[expert] = MXFP4Reference.dequantize(q, e)

    state_dict = {
        "experts.gate_up_proj": gate_up_weight.transpose(0, 2, 1),
        "experts.down_proj": np.zeros(
            (num_experts, moe_dim, hidden_dim), dtype=np.float32
        ),
        "experts.gate_up_proj_bias": np.zeros(
            (num_experts, 2 * moe_dim), dtype=np.float32
        ),
        "experts.down_proj_bias": np.zeros(
            (num_experts, hidden_dim), dtype=np.float32
        ),
        "experts.gate_up_proj.weight.q": gate_q,
        "experts.gate_up_proj.weight.e": gate_e,
        "experts.down_proj.weight.q": np.zeros(
            (num_experts, hidden_dim, moe_dim // 2), dtype=np.uint8
        ),
        "experts.down_proj.weight.e": np.zeros(
            (num_experts, hidden_dim, moe_dim // QK_MXFP4), dtype=np.uint8
        ),
    }

    moe.enable_mxfp4()
    moe.load_state_dict(state_dict, strict=False)
    assert moe._has_mxfp4_weights()

    hidden = rng.standard_normal((tokens, hidden_dim)).astype(np.float32)
    assignments = rng.integers(0, num_experts, size=(tokens,), dtype=np.int32)

    with Graph(
        "mxfp4_moe_grouped_matmul",
        input_types=[
            TensorType(
                DType.float32,
                [tokens, hidden_dim],
                DeviceRef.CPU(),
            )
        ],
        custom_extensions=[KERNELS_DIR],
    ) as graph:
        (hidden_in,) = graph.inputs
        assignments_const = ops.constant(
            assignments, dtype=DType.int32, device=DeviceRef.CPU()
        ).tensor
        assert moe._gate_up_linear is not None
        out = moe._gate_up_linear.grouped_matmul(
            hidden_in,
            assignments_const,
        )
        graph.output(out)

    session = InferenceSession(devices=[CPU()])
    model = session.load(
        graph,
        weights_registry={
            "experts.gate_up_proj.weight.q": gate_q,
            "experts.gate_up_proj.weight.e": gate_e,
        },
    )

    (result_tensor,) = model.execute(Tensor.from_numpy(hidden).to(CPU()))
    module_out = result_tensor.to(CPU()).to_numpy()

    reference = run_grouped_matmul(gate_q, gate_e, hidden, assignments)

    np.testing.assert_allclose(module_out, reference, rtol=1e-4, atol=1e-4)


def test_moe_without_mxfp4_weights_stays_disabled() -> None:
    rng = np.random.default_rng(1)
    hidden_dim = 32
    moe_dim = 32
    num_experts = 2

    config = _make_config(
        hidden_size=hidden_dim,
        moe_dim=moe_dim,
        num_experts=num_experts,
        dtype=DType.float32,
    )

    moe = GptOssMoE(config)

    state_dict = {
        "experts.gate_up_proj": rng.standard_normal(
            (num_experts, hidden_dim, 2 * moe_dim)
        ).astype(np.float32),
        "experts.down_proj": rng.standard_normal(
            (num_experts, moe_dim, hidden_dim)
        ).astype(np.float32),
        "experts.gate_up_proj_bias": rng.standard_normal(
            (num_experts, 2 * moe_dim)
        ).astype(np.float32),
        "experts.down_proj_bias": rng.standard_normal(
            (num_experts, hidden_dim)
        ).astype(np.float32),
    }

    moe.load_state_dict(state_dict, strict=False)
    assert not moe._has_mxfp4_weights()
