from __future__ import annotations

import pytest

try:  # pragma: no cover - optional dependency
    from max.graph import Weight  # noqa: F401
except ImportError:
    pytest.skip(
        "MAX SDK is required for architecture metadata tests.",
        allow_module_level=True,
    )

from max.pipelines.lib import SupportedEncoding  # noqa: E402

from packages.gpt_oss_max.src.architecture.arch import gpt_oss_arch


def test_mxfp4_encoding_exposed_when_available() -> None:
    encoding = getattr(SupportedEncoding, "mxfp4", None)
    if encoding is None:
        pytest.skip("MXFP4 encoding not provided by this MAX build")
    assert encoding in gpt_oss_arch.supported_encodings
