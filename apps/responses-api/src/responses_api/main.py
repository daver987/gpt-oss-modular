"""Entrypoint for the Responses API server."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import uvicorn

REPO_ROOT = Path(__file__).resolve().parents[4]
APP_SRC_DIR = REPO_ROOT / "apps" / "responses-api" / "src"
for path in (REPO_ROOT, APP_SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from responses_api.config import _env_flag  # noqa: E402
from responses_api.core.server import create_app  # noqa: E402


def _default_bool_env(var: str, *, default: bool) -> str:
    return "on" if _env_flag(os.environ.get(var), default=default) else "off"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Responses API server")
    parser.add_argument(
        "--upstream",
        default=os.environ.get("MAX_UPSTREAM", "http://127.0.0.1:8000"),
        help="MAX serve upstream base URL",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.environ.get("PORT", "9000")),
        help="Port to expose the Responses API (default: %(default)s)",
    )
    parser.add_argument(
        "--backend",
        choices=("max", "stub"),
        default=os.environ.get("RESPONSES_BACKEND", "max"),
        help="Inference backend to use (overrides RESPONSES_BACKEND).",
    )
    parser.add_argument(
        "--stub-text",
        default=os.environ.get(
            "RESPONSES_STUB_TEXT",
            "This is a stubbed response from the MXFP4 server stub backend.",
        ),
        help="Stub text when backend=stub.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=float(os.environ.get("REQUEST_TIMEOUT", "300")),
        help="HTTP timeout when contacting MAX (seconds).",
    )
    parser.add_argument(
        "--stream-chunk-size",
        type=int,
        default=int(os.environ.get("STREAM_CHUNK_SIZE", "80")),
        help="Chunk size for SSE deltas (characters).",
    )
    parser.add_argument(
        "--browser-tool",
        choices=("on", "off"),
        default=_default_bool_env("ENABLE_BROWSER_TOOL", default=True),
        help=(
            "Enable or disable the browser tool (default mirrors"
            " ENABLE_BROWSER_TOOL)."
        ),
    )
    parser.add_argument(
        "--code-interpreter",
        choices=("on", "off"),
        default=_default_bool_env("ENABLE_CODE_INTERPRETER", default=True),
        help="Enable or disable the code interpreter tool.",
    )
    return parser


def _apply_args(args: argparse.Namespace) -> None:
    os.environ["MAX_UPSTREAM"] = args.upstream
    os.environ["RESPONSES_BACKEND"] = args.backend
    os.environ["RESPONSES_STUB_TEXT"] = args.stub_text
    os.environ["REQUEST_TIMEOUT"] = str(args.request_timeout)
    os.environ["STREAM_CHUNK_SIZE"] = str(args.stream_chunk_size)
    os.environ["ENABLE_BROWSER_TOOL"] = (
        "1" if args.browser_tool == "on" else "0"
    )
    os.environ["ENABLE_CODE_INTERPRETER"] = (
        "1" if args.code_interpreter == "on" else "0"
    )


app = create_app()


if __name__ == "__main__":
    parser = _build_parser()
    parsed = parser.parse_args()
    _apply_args(parsed)
    app = create_app()  # rebuild with the latest environment overrides
    uvicorn.run(
        "responses_api.main:app",
        host="0.0.0.0",
        port=parsed.port,
        reload=False,
    )
