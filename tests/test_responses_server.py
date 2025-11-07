from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TYPE_CHECKING

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


if TYPE_CHECKING:
    from gpt_oss_max.responses.config import ResponsesConfig


_NO_OVERRIDE = object()


def build_app(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
    *,
    config_override: ResponsesConfig | None = None,
    python_tool_override: Any | object = _NO_OVERRIDE,
    browser_tool_override: Any | object = _NO_OVERRIDE,
) -> Any:
    import asyncio
    import gpt_oss_max.responses as responses_pkg
    from gpt_oss_max.responses.config import ResponsesConfig
    from gpt_oss_max.responses.types import (
        CodeInterpreterCallItem,
        CodeInterpreterOutputLogs,
        TextContentItem,
        WebSearchActionSearch,
        WebSearchCallItem,
    )

    class DummyBackend:
        def __init__(self, resp: dict[str, Any]) -> None:
            self._response = resp
            self.last_payload: dict[str, Any] | None = None

        async def complete(self, data: dict[str, Any]) -> dict[str, Any]:
            self.last_payload = data
            return self._response

        async def stream(self, data: dict[str, Any]):
            self.last_payload = data
            message = self._response["choices"][0]["message"]
            text = message.get("content", "")
            if text:
                midpoint = max(1, len(text) // 2)
                parts = [text[:midpoint], text[midpoint:]]
                for part in parts:
                    yield {
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": part},
                            }
                        ]
                    }
                    await asyncio.sleep(0)
            yield {
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": "stop",
                    }
                ],
                "usage": self._response.get("usage"),
            }

        async def aclose(self) -> None:  # pragma: no cover - stub
            return None

    class DummyPythonTool:
        def run(self, code: str):
            class Result:
                code = code
                logs = "executed"

            return Result()

        def to_response_item(self, call_id: str, result: Any):
            return CodeInterpreterCallItem(
                id=call_id,
                status="completed",
                code=result.code,
                outputs=[CodeInterpreterOutputLogs(type="logs", logs=result.logs)],
            )

    class DummyBrowserTool:
        async def to_response_item(self, call_id: str, query: str):
            return (
                WebSearchCallItem(
                    id=call_id,
                    status="completed",
                    action=WebSearchActionSearch(type="search", query=query),
                ),
                [TextContentItem(type="text", text=f"Result for {query}")],
            )

    config = config_override or ResponsesConfig(
        backend="stub",
        stub_text="unused",
        enable_browser_tool=True,
        enable_code_interpreter=True,
        stream_chunk_size=4,
    )

    backend = DummyBackend(payload)

    python_tool = (
        DummyPythonTool()
        if python_tool_override is _NO_OVERRIDE
        else python_tool_override
    )
    browser_tool = (
        DummyBrowserTool()
        if browser_tool_override is _NO_OVERRIDE
        else browser_tool_override
    )

    app = responses_pkg.create_app(
        config=config,
        backend=backend,
        python_tool=python_tool,
        browser_tool=browser_tool,
    )

    app.state._dummy_backend = backend  # type: ignore[attr-defined]
    return app


@pytest.mark.asyncio
async def test_responses_non_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "id": "chatcmpl-123",
        "created": 1700000000,
        "model": "openai/gpt-oss-20b",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Hello from MAX",
                }
            }
        ],
        "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10},
    }
    app = build_app(monkeypatch, payload)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "input": [{"role": "user", "content": "hello"}],
                "max_output_tokens": 32,
                "instructions": "Be thorough",
            },
        )
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "completed"
    assert body["output"][0]["content"][0]["text"] == "Hello from MAX"
    assert body["usage"]["total_tokens"] == 10

    backend = app.state._dummy_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    first_message = backend.last_payload["messages"][0]
    assert isinstance(first_message["content"], list)
    assert first_message["content"][0]["type"] == "system_content"
    assert first_message["content"][1]["type"] == "text"
    assert first_message["content"][1]["text"] == "Be thorough"


@pytest.mark.asyncio
async def test_responses_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = {
        "id": "chatcmpl-456",
        "created": 1700000001,
        "model": "openai/gpt-oss-20b",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Streaming reply",
                }
            }
        ],
        "usage": {"prompt_tokens": 3, "completion_tokens": 5, "total_tokens": 8},
    }
    app = build_app(monkeypatch, payload)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "input": [{"role": "user", "content": "hello"}],
                "stream": True,
            },
        )
    assert response.status_code == 200
    chunks = response.text.strip().split("\n\n")
    assert chunks[-1] == "data: [DONE]"
    final_event = json.loads(chunks[-2].removeprefix("data: "))
    assert final_event["type"] == "response.completed"
    assert final_event["response"]["status"] == "completed"

    backend = app.state._dummy_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    assert backend.last_payload.get("messages")


@pytest.mark.asyncio
async def test_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(
        monkeypatch,
        {
            "id": "chatcmpl-789",
            "created": 1700000002,
            "model": "openai/gpt-oss-20b",
            "choices": [{"message": {"role": "assistant", "content": "ok"}}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


@pytest.mark.asyncio
async def test_response_format_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    from gpt_oss_max.responses.config import ResponsesConfig

    payload = {
        "id": "chatcmpl-101",
        "created": 1700000003,
        "model": "openai/gpt-oss-20b",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "Structured output",
                }
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 4, "total_tokens": 6},
    }

    config = ResponsesConfig(
        backend="stub",
        stub_text="unused",
        enable_browser_tool=True,
        enable_code_interpreter=False,
        stream_chunk_size=4,
    )

    app = build_app(
        monkeypatch, payload, config_override=config, python_tool_override=None
    )
    transport = httpx.ASGITransport(app=app)
    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "test_response",
            "schema": {
                "type": "object",
                "properties": {"answer": {"type": "string"}},
                "required": ["answer"],
            },
        },
    }
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "input": [{"role": "user", "content": "hello"}],
                "response_format": schema,
            },
        )
    assert response.status_code == 200
    backend = app.state._dummy_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    assert backend.last_payload.get("response_format") == schema


@pytest.mark.asyncio
async def test_tools_filtered_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from gpt_oss_max.responses.config import ResponsesConfig

    payload = {
        "id": "chatcmpl-102",
        "created": 1700000004,
        "model": "openai/gpt-oss-20b",
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": "No tools",
                }
            }
        ],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }

    config = ResponsesConfig(
        backend="stub",
        stub_text="unused",
        enable_browser_tool=False,
        enable_code_interpreter=False,
        stream_chunk_size=4,
    )

    app = build_app(
        monkeypatch,
        payload,
        config_override=config,
        python_tool_override=None,
        browser_tool_override=None,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "input": [{"role": "user", "content": "hello"}],
                "tools": [
                    {"type": "code_interpreter"},
                    {"type": "web_search"},
                ],
            },
        )
    assert response.status_code == 200
    backend = app.state._dummy_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    assert "tools" not in backend.last_payload


def test_responses_config_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from gpt_oss_max.responses.config import ResponsesConfig

    monkeypatch.setenv("RESPONSES_BACKEND", "stub")
    monkeypatch.setenv("MAX_UPSTREAM", "http://example.com")
    monkeypatch.setenv("RESPONSES_STUB_TEXT", "stub-value")
    monkeypatch.setenv("ENABLE_BROWSER_TOOL", "0")
    monkeypatch.setenv("ENABLE_CODE_INTERPRETER", "0")
    monkeypatch.setenv("REQUEST_TIMEOUT", "123")
    monkeypatch.setenv("STREAM_CHUNK_SIZE", "15")

    config = ResponsesConfig.from_env()
    assert config.backend == "stub"
    assert config.max_upstream == "http://example.com"
    assert config.stub_text == "stub-value"
    assert config.enable_browser_tool is False
    assert config.enable_code_interpreter is False
    assert config.request_timeout == 123.0
    assert config.stream_chunk_size == 15
