from __future__ import annotations

import pytest

try:
    from max.pipelines.lib import SupportedEncoding
except ImportError as exc:  # pragma: no cover - optional dependency
    pytest.skip(
        f"MAX SDK is required for architecture metadata tests: {exc}",
        allow_module_level=True,
    )

from gpt_oss_max.architecture.arch import gpt_oss_arch


def test_mxfp4_encoding_exposed_when_available() -> None:
    encoding = getattr(SupportedEncoding, "mxfp4", None)
    if encoding is None:
        pytest.skip("MXFP4 encoding not provided by this MAX build")
    assert encoding in gpt_oss_arch.supported_encodings
