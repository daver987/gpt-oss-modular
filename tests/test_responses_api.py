from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, TYPE_CHECKING, Sequence

import httpx
import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gpt_oss_max.responses.backend import StubBackend  # noqa: E402
from gpt_oss_max.responses.metrics import reset_metrics  # noqa: E402
from gpt_oss_max.responses.types import (  # noqa: E402
    CodeInterpreterCallItem,
    CodeInterpreterOutputLogs,
    FunctionCallOutputItem,
    Item,
    TextContentItem,
    WebSearchActionSearch,
    WebSearchCallItem,
)

if TYPE_CHECKING:
    from gpt_oss_max.responses.config import ResponsesConfig


_NO_OVERRIDE = object()


class RecordingStubBackend:
    def __init__(self, text: str, *, chunk_size: int = 40) -> None:
        self._backend = StubBackend(text, chunk_size=chunk_size)
        self.last_payload: dict[str, Any] | None = None

    async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
        self.last_payload = payload
        return await self._backend.complete(payload)

    async def stream(self, payload: dict[str, Any]):
        self.last_payload = payload
        async for chunk in self._backend.stream(payload):
            yield chunk

    async def aclose(self) -> None:  # pragma: no cover - passthrough
        await self._backend.aclose()


class DummyBackend:
    def __init__(self, responses: Sequence[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self._index = 0
        self.last_payload: dict[str, Any] | None = None

    def _next_response(self) -> dict[str, Any]:
        if self._index < len(self._responses):
            resp = self._responses[self._index]
            self._index += 1
            return resp
        return self._responses[-1]

    async def complete(self, data: dict[str, Any]) -> dict[str, Any]:
        self.last_payload = data
        return self._next_response()

    async def stream(self, data: dict[str, Any]):
        self.last_payload = data
        message = self._responses[-1]["choices"][0]["message"]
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
            "usage": self._responses[-1].get("usage"),
        }

    async def aclose(self) -> None:  # pragma: no cover - passthrough
        return None


def _normalize_responses(
    maybe_sequence: dict[str, Any] | Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    if isinstance(maybe_sequence, dict):
        return [maybe_sequence]
    return list(maybe_sequence)


def build_app(
    monkeypatch: pytest.MonkeyPatch,
    responses: dict[str, Any] | Sequence[dict[str, Any]],
    *,
    config_override: ResponsesConfig | None = None,
    python_tool_override: Any | object = _NO_OVERRIDE,
    browser_tool_override: Any | object = _NO_OVERRIDE,
    backend_override: Any | object = _NO_OVERRIDE,
) -> Any:
    import gpt_oss_max.responses as responses_pkg
    from gpt_oss_max.responses.config import ResponsesConfig

    class DummyPythonTool:
        def run(self, code: str):
            return SimpleNamespace(code=code, logs="executed")

        def to_response_item(self, call_id: str, result: Any):
            return CodeInterpreterCallItem(
                type="code_interpreter_call",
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

    response_list = _normalize_responses(responses)

    if backend_override is not _NO_OVERRIDE:
        backend = backend_override
    else:
        backend = DummyBackend(response_list)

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
        backend_label=config.backend,
        python_tool=python_tool,
        browser_tool=browser_tool,
    )

    app.state._test_backend = backend  # type: ignore[attr-defined]
    return app


def _default_payload(text: str) -> dict[str, Any]:
    return {
        "id": "chatcmpl-default",
        "created": 1700000000,
        "model": "openai/gpt-oss-20b",
        "choices": [{"message": {"role": "assistant", "content": text}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 2, "total_tokens": 4},
    }


@pytest.mark.asyncio
async def test_responses_non_streaming(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _default_payload("Hello from MAX")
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
    assert body["usage"]["total_tokens"] == 4

    backend = app.state._test_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    first_message = backend.last_payload["messages"][0]
    assert first_message["role"] == "system"
    assert first_message["content"][0]["type"] == "system_content"
    assert first_message["content"][1]["type"] == "text"
    assert first_message["content"][1]["text"] == "Be thorough"


@pytest.mark.asyncio
async def test_responses_streaming_with_stub_backend(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gpt_oss_max.responses.config import ResponsesConfig

    stub_text = "MXFP4 streaming stub"
    backend = RecordingStubBackend(stub_text, chunk_size=4)
    config = ResponsesConfig(
        backend="stub",
        stub_text=stub_text,
        enable_browser_tool=True,
        enable_code_interpreter=True,
        stream_chunk_size=4,
    )

    app = build_app(
        monkeypatch,
        _default_payload(stub_text),
        config_override=config,
        backend_override=backend,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "input": [{"role": "user", "content": "stream please"}],
                "stream": True,
            },
        )
    assert response.status_code == 200
    raw_chunks = [chunk for chunk in response.text.strip().split("\n\n") if chunk]
    assert raw_chunks[-1] == "data: [DONE]"

    events = [
        json.loads(chunk.split("data: ", 1)[1])
        for chunk in raw_chunks
        if chunk.startswith("data: ") and chunk != "data: [DONE]"
    ]
    delta_chunks = [
        event["delta"]
        for event in events
        if event["type"] == "response.output_text.delta"
    ]
    assert "".join(delta_chunks) == stub_text
    assert events[0]["type"] == "response.created"
    assert events[-1]["type"] == "response.completed"

    backend_payload = backend.last_payload
    assert backend_payload is not None
    assert backend_payload["messages"][0]["role"] == "system"


@pytest.mark.asyncio
async def test_health_endpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    app = build_app(monkeypatch, _default_payload("ok"))
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"ok": True}


@pytest.mark.asyncio
async def test_metrics_endpoint_reports_counters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reset_metrics()
    payload = _default_payload("Metric stub")
    backend = RecordingStubBackend("Metric stub", chunk_size=4)
    app = build_app(
        monkeypatch,
        payload,
        backend_override=backend,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "input": [{"role": "user", "content": "metrics"}],
            },
        )
        metrics_resp = await client.get("/metrics")
    assert metrics_resp.status_code == 200
    assert "gptoss_responses_requests_total" in metrics_resp.text
    assert 'backend="stub",status="completed"' in metrics_resp.text
    assert "gptoss_responses_latency_seconds" in metrics_resp.text


@pytest.mark.asyncio
async def test_metrics_track_backend_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    reset_metrics()

    class FailingBackend:
        async def complete(self, payload: dict[str, Any]) -> dict[str, Any]:
            raise RuntimeError("boom")

        async def stream(self, payload: dict[str, Any]):
            raise RuntimeError("boom")

        async def aclose(self) -> None:  # pragma: no cover
            return None

    app = build_app(
        monkeypatch,
        _default_payload("unused"),
        backend_override=FailingBackend(),
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        with pytest.raises(RuntimeError):
            await client.post(
                "/v1/responses",
                json={
                    "model": "openai/gpt-oss-20b",
                    "input": [{"role": "user", "content": "trigger failure"}],
                },
            )
        metrics_resp = await client.get("/metrics")
    assert 'gptoss_responses_backend_errors_total' in metrics_resp.text


@pytest.mark.asyncio
async def test_structured_output_schema_round_trip(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from gpt_oss_max.responses.config import ResponsesConfig

    payload = _default_payload('{"answer":"MXFP4","citations":[]}')

    config = ResponsesConfig(
        backend="stub",
        stub_text="unused",
        enable_browser_tool=True,
        enable_code_interpreter=False,
        stream_chunk_size=4,
    )

    schema = {
        "type": "json_schema",
        "json_schema": {
            "name": "mx_response",
            "schema": {
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "citations": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["answer"],
            },
        },
    }

    app = build_app(
        monkeypatch, payload, config_override=config, python_tool_override=None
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
                "response_format": schema,
            },
        )
    assert response.status_code == 200
    body = response.json()
    parsed = json.loads(body["output"][0]["content"][0]["text"])
    assert parsed["answer"] == "MXFP4"
    assert parsed["citations"] == []

    backend = app.state._test_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    assert backend.last_payload.get("response_format") == schema


@pytest.mark.asyncio
async def test_function_tools_forwarded(monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _default_payload("Tools ready")
    app = build_app(monkeypatch, payload)
    transport = httpx.ASGITransport(app=app)
    tool_definition = {
        "type": "function",
        "name": "search_docs",
        "description": "Search MXFP4 docs",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    }
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "input": [{"role": "user", "content": "Use a tool"}],
                "tools": [tool_definition],
                "tool_choice": "none",
            },
        )
    assert response.status_code == 200
    backend = app.state._test_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    assert backend.last_payload["tools"][0]["function"]["name"] == "search_docs"
    assert backend.last_payload["tool_choice"] == "none"


@pytest.mark.asyncio
async def test_tool_call_triggers_code_interpreter_session(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tool_call = {
        "id": "call_python",
        "type": "function",
        "function": {
            "name": "python",
            "arguments": json.dumps({"code": "print(1 + 1)"}),
        },
    }
    responses = [
        {
            "id": "chatcmpl-tool",
            "created": 1700000005,
            "model": "openai/gpt-oss-20b",
            "choices": [{"message": {"role": "assistant", "tool_calls": [tool_call]}}],
            "usage": None,
        },
        _default_payload("Python tool finished"),
    ]
    app = build_app(monkeypatch, responses)
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "input": [{"role": "user", "content": "run python"}],
                "tools": [{"type": "code_interpreter"}],
            },
        )
    assert response.status_code == 200
    body = response.json()
    output_types = [item["type"] for item in body["output"]]
    assert "function_call" in output_types
    assert "code_interpreter_call" in output_types
    assert any(
        item["type"] == "message" and "Python tool finished" in item["content"][0]["text"]
        for item in body["output"]
    )

    backend = app.state._test_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    assert backend.last_payload["messages"][-1]["role"] == "tool"


@pytest.mark.asyncio
async def test_harmony_roles_preserved_in_messages(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    payload = _default_payload("role test")
    app = build_app(monkeypatch, payload)
    transport = httpx.ASGITransport(app=app)

    user_entry = Item(
        role="user",
        content=[TextContentItem(type="text", text="User prompt")],
    ).model_dump()
    assistant_entry = Item(
        role="assistant",
        content=[TextContentItem(type="text", text="Assistant scratch")],
    ).model_dump()
    tool_entry = FunctionCallOutputItem(
        type="function_call_output", call_id="call_x", output="Tool output"
    ).model_dump()

    async with httpx.AsyncClient(
        transport=transport, base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/responses",
            json={
                "model": "openai/gpt-oss-20b",
                "instructions": "Preserve roles",
                "input": [user_entry, assistant_entry, tool_entry],
            },
        )
    assert response.status_code == 200

    backend = app.state._test_backend  # type: ignore[attr-defined]
    assert backend.last_payload is not None
    roles = [message["role"] for message in backend.last_payload["messages"]]
    assert roles[:4] == ["system", "user", "assistant", "tool"]


@pytest.mark.asyncio
async def test_tools_filtered_when_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    from gpt_oss_max.responses.config import ResponsesConfig

    payload = _default_payload("No tools")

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
    backend = app.state._test_backend  # type: ignore[attr-defined]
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
