from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

if os.getenv("GPTOSS_RUN_MOJO_TESTS") != "1":  # pragma: no cover
    pytest.skip(
        "Set GPTOSS_RUN_MOJO_TESTS=1 to enable Mojo kernel tests.",
        allow_module_level=True,
    )

if shutil.which("mojo") is None:  # pragma: no cover - optional dependency
    pytest.skip("Mojo compiler not available.", allow_module_level=True)
try:
    import max.tensor  # noqa: F401
except ImportError:
    pytest.skip("MAX Mojo modules not available.", allow_module_level=True)

ROOT_DIR = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT_DIR / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpt_oss_max.testing.mxfp4 import (  # noqa: E402
    MXFP4Reference,
    run_dequantize,
    run_grouped_matmul,
    run_matmul,
    run_matvec,
    run_quantize,
)

QK_MXFP4 = 32

try:
    from max.driver import accelerator_count
except Exception:  # pragma: no cover - max not available during type checking

    def accelerator_count() -> int:  # type: ignore
        return 0


@pytest.fixture(scope="module")
def rng() -> np.random.Generator:
    return np.random.default_rng(seed=0xFEED)


def _sample_weights(rng: np.random.Generator, h: int, k: int) -> np.ndarray:
    values = rng.standard_normal(size=(h, k)).astype(np.float32)
    return np.clip(values, -5.0, 5.0)


def test_quantize_matches_reference_cpu(rng: np.random.Generator) -> None:
    h, k = 3, 64
    weights = _sample_weights(rng, h, k)
    ref_q, ref_e = MXFP4Reference.quantize(weights)
    op_q, op_e = run_quantize(weights, device_kind="cpu")
    np.testing.assert_array_equal(op_q, ref_q)
    np.testing.assert_array_equal(op_e, ref_e)


def test_dequantize_matches_reference_cpu(rng: np.random.Generator) -> None:
    h, k = 2, 64
    weights = _sample_weights(rng, h, k)
    ref_q, ref_e = MXFP4Reference.quantize(weights)
    op_x = run_dequantize(ref_q, ref_e, device_kind="cpu")
    ref_x = MXFP4Reference.dequantize(ref_q, ref_e)
    np.testing.assert_array_equal(op_x, ref_x)


def test_matvec_matches_reference_cpu(rng: np.random.Generator) -> None:
    h, k = 4, 64
    weights = _sample_weights(rng, h, k)
    ref_q, ref_e = MXFP4Reference.quantize(weights)
    vector = rng.standard_normal(size=(k,)).astype(np.float32)
    result = run_matvec(ref_q, ref_e, vector, device_kind="cpu")
    expected = MXFP4Reference.dequantize(ref_q, ref_e) @ vector
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def test_matmul_matches_reference_cpu(rng: np.random.Generator) -> None:
    h, k, n = 3, 64, 5
    weights = _sample_weights(rng, h, k)
    ref_q, ref_e = MXFP4Reference.quantize(weights)
    matrix = rng.standard_normal(size=(k, n)).astype(np.float32)
    result = run_matmul(ref_q, ref_e, matrix, device_kind="cpu")
    expected = MXFP4Reference.dequantize(ref_q, ref_e) @ matrix
    np.testing.assert_allclose(result, expected, rtol=1e-5, atol=1e-5)


def test_grouped_matmul_matches_reference_cpu(rng: np.random.Generator) -> None:
    num_experts = 2
    out_features = 4
    in_features = 32
    tokens = 6
    weights = rng.standard_normal(size=(num_experts, out_features, in_features)).astype(
        np.float32
    )
    q_all = np.zeros((num_experts, out_features, in_features // 2), dtype=np.uint8)
    e_all = np.zeros(
        (num_experts, out_features, in_features // QK_MXFP4), dtype=np.uint8
    )
    float_weights = np.zeros_like(weights)
    for expert in range(num_experts):
        q, e = MXFP4Reference.quantize(weights[expert])
        q_all[expert] = q
        e_all[expert] = e
        float_weights[expert] = MXFP4Reference.dequantize(q, e)
    hidden = rng.standard_normal(size=(tokens, in_features)).astype(np.float32)
    assignments = rng.integers(0, num_experts, size=(tokens,), dtype=np.int32)
    result = run_grouped_matmul(q_all, e_all, hidden, assignments)
    expected = np.zeros((tokens, out_features), dtype=np.float32)
    for idx in range(tokens):
        expert = assignments[idx]
        expected[idx] = float_weights[expert] @ hidden[idx]
    np.testing.assert_allclose(result, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.skipif(
    accelerator_count() == 0, reason="No accelerator available for GPU test"
)
def test_matvec_gpu_matches_reference(rng: np.random.Generator) -> None:
    h, k = 2, 64
    weights = _sample_weights(rng, h, k)
    ref_q, ref_e = MXFP4Reference.quantize(weights)
    vector = rng.standard_normal(size=(k,)).astype(np.float32)
    result_gpu = run_matvec(ref_q, ref_e, vector, device_kind="gpu")
    expected = MXFP4Reference.dequantize(ref_q, ref_e) @ vector
    np.testing.assert_allclose(result_gpu, expected, rtol=1e-5, atol=1e-5)
