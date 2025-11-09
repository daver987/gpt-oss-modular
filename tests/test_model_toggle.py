from __future__ import annotations

import pytest

try:
    from packages.gpt_oss_max.src.architecture.model import (
        MXFP4_DISABLE_ENV,
        MXFP4_FORCE_ENV,
        MXFP4_KERNELS_ENV,
        should_enable_mxfp4,
    )
except ImportError as exc:  # pragma: no cover - optional dependency
    pytest.skip(
        f"MAX SDK is required for MXFP4 toggle tests: {exc}",
        allow_module_level=True,
    )


def test_should_enable_mxfp4_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MXFP4_DISABLE_ENV, raising=False)
    monkeypatch.delenv(MXFP4_FORCE_ENV, raising=False)
    state = {"layer.weight.q": object()}
    assert should_enable_mxfp4(state)


def test_should_enable_mxfp4_no_quant(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MXFP4_DISABLE_ENV, raising=False)
    monkeypatch.delenv(MXFP4_FORCE_ENV, raising=False)
    assert not should_enable_mxfp4({"layer.weight": object()})


def test_should_enable_mxfp4_disable_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MXFP4_DISABLE_ENV, "1")
    assert not should_enable_mxfp4({"layer.weight.q": object()})


def test_should_enable_mxfp4_force_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(MXFP4_DISABLE_ENV, raising=False)
    monkeypatch.setenv(MXFP4_FORCE_ENV, "1")
    assert should_enable_mxfp4({"layer.weight.q": object()})


def test_should_enable_mxfp4_force_env_without_weights(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MXFP4_FORCE_ENV, "1")
    with pytest.raises(ValueError):
        should_enable_mxfp4({"layer.weight": object()})


def test_should_enable_mxfp4_raises_when_kernels_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(MXFP4_DISABLE_ENV, raising=False)
    monkeypatch.delenv(MXFP4_FORCE_ENV, raising=False)
    monkeypatch.setenv(MXFP4_KERNELS_ENV, "/nonexistent/path")
    with pytest.raises(RuntimeError):
        should_enable_mxfp4({"layer.weight.q": object()})
