from __future__ import annotations

import os
from dataclasses import dataclass


def _env_flag(value: str | None, *, default: bool) -> bool:
    if value is None:
        return default
    value = value.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    return default


@dataclass(kw_only=True)
class ResponsesConfig:
    backend: str = "max"
    max_upstream: str = "http://127.0.0.1:8000"
    request_timeout: float = 300.0
    enable_browser_tool: bool = True
    enable_code_interpreter: bool = True
    stub_text: str = (
        "This is a stubbed response from the MXFP4 server stub backend."
    )
    stream_chunk_size: int = 80

    @classmethod
    def from_env(cls) -> "ResponsesConfig":
        return cls(
            backend=os.environ.get("RESPONSES_BACKEND", "max"),
            max_upstream=os.environ.get(
                "MAX_UPSTREAM", "http://127.0.0.1:8000"
            ),
            request_timeout=float(os.environ.get("REQUEST_TIMEOUT", "300")),
            enable_browser_tool=_env_flag(
                os.environ.get("ENABLE_BROWSER_TOOL"), default=True
            ),
            enable_code_interpreter=_env_flag(
                os.environ.get("ENABLE_CODE_INTERPRETER"), default=True
            ),
            stub_text=os.environ.get(
                "RESPONSES_STUB_TEXT",
                (
                    "This is a stubbed response from the MXFP4 server stub"
                    " backend."
                ),
            ),
            stream_chunk_size=int(os.environ.get("STREAM_CHUNK_SIZE", "80")),
        )
