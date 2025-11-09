from __future__ import annotations

import asyncio
import json
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
import logging
from typing import (
    Any,
    AsyncGenerator,
    Callable,
    Dict,
    List,
    Optional,
    Sequence,
    Tuple,
)

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CONTENT_TYPE_LATEST

from .backend import Backend, MaxBackend, StubBackend
from responses_api.config import ResponsesConfig
from .conversation import request_to_messages, tools_payload
from .events import (
    ResponseCompletedEvent,
    ResponseContentPartAdded,
    ResponseContentPartDone,
    ResponseCreatedEvent,
    ResponseEvent,
    ResponseOutputItemAdded,
    ResponseOutputItemDone,
    ResponseOutputTextDelta,
    ResponseOutputTextDone,
)
from responses_api.tools.browser import SimpleBrowser
from responses_api.tools.python import PythonResult, PythonTool
from .metrics import (
    UsageInfo,
    latest_metrics,
    record_backend_error,
    record_request_completion,
)
from .types import (
    DEFAULT_TEMPERATURE,
    FunctionCallItem,
    Item,
    ResponsesRequest,
    ResponseObject,
    TextContentItem,
    Usage,
)


def _now() -> int:
    return int(time.time())


def _chunk_text(text: str, size: int) -> List[str]:
    return [
        text[i : i + size]
        for i in range(0, len(text), size)
        if text[i : i + size]
    ]


@dataclass
class StreamingOutcome:
    text: str
    tool_calls: List[Dict[str, Any]]
    usage: Optional[Usage]
    finish_reason: Optional[str]


logger = logging.getLogger("gpt_oss_max.responses")


class ResponseOrchestrator:
    def __init__(
        self,
        backend: Backend,
        python_tool: Optional[PythonTool],
        browser_tool: Optional[SimpleBrowser],
        *,
        chunk_size: int,
        backend_label: str,
    ) -> None:
        self.backend = backend
        self.python_tool = python_tool
        self.browser_tool = browser_tool
        self.chunk_size = chunk_size
        self.backend_label = backend_label
        self.sequence = 0

    def _next_sequence(self) -> int:
        self.sequence += 1
        return self.sequence

    async def run(
        self,
        request: ResponsesRequest,
        emit: Callable[[ResponseEvent], None],
    ) -> ResponseObject:
        response_id = f"resp_{uuid.uuid4().hex}"
        logger.info(
            "responses request started",
            extra={
                "event": "responses_start",
                "response_id": response_id,
                "model": request.model,
                "backend": self.backend_label,
            },
        )
        output_items: List[Any] = []
        allow_browser = self.browser_tool is not None
        allow_code = self.python_tool is not None
        messages = request_to_messages(
            request,
            allow_browser=allow_browser,
            allow_code_interpreter=allow_code,
        )
        tool_defs = tools_payload(
            request.tools or [],
            allow_browser=allow_browser,
            allow_code_interpreter=allow_code,
        )
        usage: Optional[Usage] = None

        response_obj = ResponseObject(
            id=response_id,
            created_at=_now(),
            instructions=request.instructions,
            model=request.model,
            output=[],
            status="in_progress",
        )
        emit(
            ResponseCreatedEvent(
                response=response_obj,
                sequence_number=self._next_sequence(),
            )
        )

        started_at = time.perf_counter()

        while True:
            payload: Dict[str, Any] = {
                "model": request.model,
                "messages": messages,
                "temperature": request.temperature or DEFAULT_TEMPERATURE,
            }
            if request.max_output_tokens:
                payload["max_tokens"] = request.max_output_tokens
            if tool_defs:
                payload["tools"] = tool_defs
                if request.tool_choice and request.tool_choice != "auto":
                    payload["tool_choice"] = request.tool_choice
            if request.response_format:
                payload["response_format"] = request.response_format

            should_stream = request.stream and not tool_defs

            if should_stream:
                try:
                    outcome = await self._stream_completion(
                        payload, output_items, emit
                    )
                except Exception:
                    record_backend_error(self.backend_label, "stream")
                    logger.exception(
                        "responses streaming failed",
                        extra={
                            "event": "responses_stream_error",
                            "response_id": response_id,
                            "backend": self.backend_label,
                        },
                    )
                    raise
                usage = outcome.usage or usage
                if outcome.tool_calls:
                    messages.append(
                        {"role": "assistant", "tool_calls": outcome.tool_calls}
                    )
                    await self._handle_tool_calls(
                        outcome.tool_calls, messages, output_items, emit
                    )
                    continue

                final_response = ResponseObject(
                    id=response_id,
                    created_at=response_obj.created_at,
                    instructions=request.instructions,
                    model=request.model,
                    output=output_items,
                    usage=usage,
                    status="completed",
                )
                record_request_completion(
                    self.backend_label,
                    status=final_response.status,
                    started_at=started_at,
                    usage=self._usage_info(usage),
                )
                logger.info(
                    "responses request completed",
                    extra={
                        "event": "responses_completed",
                        "response_id": response_id,
                        "backend": self.backend_label,
                        "status": final_response.status,
                        "prompt_tokens": getattr(
                            final_response.usage, "input_tokens", 0
                        ),
                        "completion_tokens": getattr(
                            final_response.usage, "output_tokens", 0
                        ),
                    },
                )
                emit(
                    ResponseCompletedEvent(
                        response=final_response,
                        sequence_number=self._next_sequence(),
                    )
                )
                return final_response

            try:
                completion = await self.backend.complete(payload)
            except Exception:
                record_backend_error(self.backend_label, "complete")
                logger.exception(
                    "responses completion failed",
                    extra={
                        "event": "responses_complete_error",
                        "response_id": response_id,
                        "backend": self.backend_label,
                    },
                )
                raise
            usage = self._extract_usage(completion) or usage

            choice = completion["choices"][0]
            message = choice["message"]
            tool_calls = message.get("tool_calls") or []

            if tool_calls:
                messages.append({"role": "assistant", "tool_calls": tool_calls})
                await self._handle_tool_calls(
                    tool_calls, messages, output_items, emit
                )
                continue

            final_text = self._message_to_text(message.get("content"))
            await self._emit_text_item(final_text, output_items, emit)

            final_response = ResponseObject(
                id=response_id,
                created_at=response_obj.created_at,
                instructions=request.instructions,
                model=request.model,
                output=output_items,
                usage=usage,
                status="completed",
            )
            record_request_completion(
                self.backend_label,
                status=final_response.status,
                started_at=started_at,
                usage=self._usage_info(usage),
            )
            logger.info(
                "responses request completed",
                extra={
                    "event": "responses_completed",
                    "response_id": response_id,
                    "backend": self.backend_label,
                    "status": final_response.status,
                    "prompt_tokens": getattr(
                        final_response.usage, "input_tokens", 0
                    ),
                    "completion_tokens": getattr(
                        final_response.usage, "output_tokens", 0
                    ),
                },
            )
            emit(
                ResponseCompletedEvent(
                    response=final_response,
                    sequence_number=self._next_sequence(),
                )
            )
            return final_response

    def _extract_usage(self, completion: Dict[str, Any]) -> Optional[Usage]:
        usage_data = completion.get("usage")
        if not usage_data:
            return None
        return Usage(
            input_tokens=usage_data.get("prompt_tokens", 0),
            output_tokens=usage_data.get("completion_tokens", 0),
            total_tokens=usage_data.get("total_tokens", 0),
        )

    def _usage_info(self, usage: Optional[Usage]) -> Optional[UsageInfo]:
        if usage is None:
            return None
        return UsageInfo(
            prompt_tokens=getattr(usage, "input_tokens", None),
            completion_tokens=getattr(usage, "output_tokens", None),
        )

    def _message_to_text(self, content: Any) -> str:
        if isinstance(content, str):
            return content
        if isinstance(content, Sequence):
            return "".join(
                part.get("text", "")
                for part in content
                if isinstance(part, dict)
            )
        return ""

    async def _emit_text_item(
        self,
        text: str,
        output_items: List[Any],
        emit: Callable[[ResponseEvent], None],
    ) -> None:
        assistant_item = Item(
            id=f"item_{uuid.uuid4().hex}",
            role="assistant",
            content=[TextContentItem(type="output_text", text=text)],
            status="completed",
        )
        output_items.append(assistant_item)
        output_index = len(output_items) - 1
        emit(
            ResponseOutputItemAdded(
                output_index=output_index,
                item=assistant_item,
                sequence_number=self._next_sequence(),
            )
        )
        emit(
            ResponseContentPartAdded(
                item_id=assistant_item.id,
                output_index=output_index,
                content_index=0,
                part=assistant_item.content[0],
                sequence_number=self._next_sequence(),
            )
        )
        for chunk in _chunk_text(text, self.chunk_size):
            emit(
                ResponseOutputTextDelta(
                    item_id=assistant_item.id,
                    output_index=output_index,
                    content_index=0,
                    delta=chunk,
                    sequence_number=self._next_sequence(),
                )
            )
            await asyncio.sleep(0)
        emit(
            ResponseOutputTextDone(
                item_id=assistant_item.id,
                output_index=output_index,
                content_index=0,
                text=text,
                sequence_number=self._next_sequence(),
            )
        )
        emit(
            ResponseContentPartDone(
                item_id=assistant_item.id,
                output_index=output_index,
                content_index=0,
                part=assistant_item.content[0],
                sequence_number=self._next_sequence(),
            )
        )
        emit(
            ResponseOutputItemDone(
                output_index=output_index,
                item=assistant_item,
                sequence_number=self._next_sequence(),
            )
        )

    async def _stream_completion(
        self,
        payload: Dict[str, Any],
        output_items: List[Any],
        emit: Callable[[ResponseEvent], None],
    ) -> StreamingOutcome:
        text_parts: List[str] = []
        tool_calls_state: Dict[int, Dict[str, Any]] = {}
        usage: Optional[Usage] = None
        assistant_item: Optional[Item] = None
        assistant_index: Optional[int] = None
        finish_reason: Optional[str] = None

        async for chunk in self.backend.stream(payload):
            await asyncio.sleep(0)
            usage_data = chunk.get("usage")
            if usage_data:
                usage = Usage(
                    input_tokens=usage_data.get("prompt_tokens", 0),
                    output_tokens=usage_data.get("completion_tokens", 0),
                    total_tokens=usage_data.get("total_tokens", 0),
                )

            for choice in chunk.get("choices", []):
                finish_reason = choice.get("finish_reason") or finish_reason
                delta = choice.get("delta") or {}

                piece = delta.get("content")
                if piece:
                    if assistant_item is None:
                        assistant_item = Item(
                            id=f"item_{uuid.uuid4().hex}",
                            role="assistant",
                            content=[
                                TextContentItem(type="output_text", text="")
                            ],
                            status="in_progress",
                        )
                        output_items.append(assistant_item)
                        assistant_index = len(output_items) - 1
                        emit(
                            ResponseOutputItemAdded(
                                output_index=assistant_index,
                                item=assistant_item,
                                sequence_number=self._next_sequence(),
                            )
                        )
                        emit(
                            ResponseContentPartAdded(
                                item_id=assistant_item.id,
                                output_index=assistant_index,
                                content_index=0,
                                part=assistant_item.content[0],
                                sequence_number=self._next_sequence(),
                            )
                        )
                    text_parts.append(piece)
                    emit(
                        ResponseOutputTextDelta(
                            item_id=assistant_item.id,
                            output_index=assistant_index or 0,
                            content_index=0,
                            delta=piece,
                            sequence_number=self._next_sequence(),
                        )
                    )

                for tc_delta in delta.get("tool_calls") or []:
                    idx = tc_delta.get("index", 0)
                    state = tool_calls_state.setdefault(
                        idx,
                        {"id": "", "function": {"name": "", "arguments": ""}},
                    )
                    if "id" in tc_delta:
                        state["id"] = tc_delta["id"]
                    func_delta = tc_delta.get("function") or {}
                    if "name" in func_delta:
                        state["function"]["name"] += func_delta["name"]
                    if "arguments" in func_delta:
                        state["function"]["arguments"] += func_delta[
                            "arguments"
                        ]

        final_text = "".join(text_parts)
        if assistant_item is not None and assistant_index is not None:
            assistant_item.content[0].text = final_text
            assistant_item.status = "completed"
            emit(
                ResponseOutputTextDone(
                    item_id=assistant_item.id,
                    output_index=assistant_index,
                    content_index=0,
                    text=final_text,
                    sequence_number=self._next_sequence(),
                )
            )
            emit(
                ResponseContentPartDone(
                    item_id=assistant_item.id,
                    output_index=assistant_index,
                    content_index=0,
                    part=assistant_item.content[0],
                    sequence_number=self._next_sequence(),
                )
            )
            emit(
                ResponseOutputItemDone(
                    output_index=assistant_index,
                    item=assistant_item,
                    sequence_number=self._next_sequence(),
                )
            )

        tool_calls: List[Dict[str, Any]] = []
        for idx in sorted(tool_calls_state):
            state = tool_calls_state[idx]
            function_state = state.get("function", {})
            name = function_state.get("name", "")
            arguments = function_state.get("arguments", "")
            if not name and not arguments:
                continue
            tool_calls.append(
                {
                    "id": state.get("id") or f"call_{uuid.uuid4().hex}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    },
                }
            )

        return StreamingOutcome(
            text=final_text,
            tool_calls=tool_calls,
            usage=usage,
            finish_reason=finish_reason,
        )

    async def _handle_tool_calls(
        self,
        tool_calls: Sequence[Dict[str, Any]],
        messages: List[Dict[str, Any]],
        output_items: List[Any],
        emit: Callable[[ResponseEvent], None],
    ) -> None:
        for tool_call in tool_calls:
            call_id = tool_call.get("id", f"call_{uuid.uuid4().hex}")
            function = tool_call.get("function", {})
            name = function.get("name", "")
            arguments = function.get("arguments", "{}")

            fc_item = FunctionCallItem(
                type="function_call",
                id=f"fc_{uuid.uuid4().hex}",
                call_id=call_id,
                name=name,
                arguments=arguments,
            )
            output_items.append(fc_item)
            emit(
                ResponseOutputItemAdded(
                    output_index=len(output_items) - 1,
                    item=fc_item,
                    sequence_number=self._next_sequence(),
                )
            )

            if name in {"python", "code_interpreter"} and self.python_tool:
                result = await self._run_python(arguments)
                ci_item = self.python_tool.to_response_item(call_id, result)
                output_items.append(ci_item)
                emit(
                    ResponseOutputItemAdded(
                        output_index=len(output_items) - 1,
                        item=ci_item,
                        sequence_number=self._next_sequence(),
                    )
                )
                emit(
                    ResponseOutputItemDone(
                        output_index=len(output_items) - 1,
                        item=ci_item,
                        sequence_number=self._next_sequence(),
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": result.logs,
                    }
                )
            elif (
                name.startswith("browser") or name == "web_search"
            ) and self.browser_tool:
                try:
                    arguments_dict = json.loads(arguments) if arguments else {}
                except json.JSONDecodeError:
                    arguments_dict = {}
                query = arguments_dict.get("query", "")
                browser_item, summary_parts = (
                    await self.browser_tool.to_response_item(call_id, query)
                )
                output_items.append(browser_item)
                emit(
                    ResponseOutputItemAdded(
                        output_index=len(output_items) - 1,
                        item=browser_item,
                        sequence_number=self._next_sequence(),
                    )
                )
                emit(
                    ResponseOutputItemDone(
                        output_index=len(output_items) - 1,
                        item=browser_item,
                        sequence_number=self._next_sequence(),
                    )
                )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": "\n".join(
                            part.text for part in summary_parts
                        ),
                    }
                )
            else:
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": "Tool not implemented.",
                    }
                )

    async def _run_python(self, arguments: str) -> PythonResult:
        if not self.python_tool:
            raise RuntimeError("Python tool is disabled")
        try:
            payload = json.loads(arguments) if arguments else {}
        except json.JSONDecodeError:
            payload = {"code": arguments}
        code = payload.get("code", "")
        return self.python_tool.run(code)


def build_backend(config: ResponsesConfig) -> Tuple[Backend, str]:
    backend = config.backend.lower()
    if backend == "stub":
        return (
            StubBackend(config.stub_text, chunk_size=config.stream_chunk_size),
            "stub",
        )
    return (
        MaxBackend(config.max_upstream, config.request_timeout),
        backend or "max",
    )


def build_python_tool(config: ResponsesConfig) -> Optional[PythonTool]:
    if not config.enable_code_interpreter:
        return None
    return PythonTool()


def build_browser_tool(config: ResponsesConfig) -> Optional[SimpleBrowser]:
    if not config.enable_browser_tool:
        return None
    return SimpleBrowser()


def create_app(
    config: ResponsesConfig | None = None,
    *,
    backend: Backend | None = None,
    backend_label: str | None = None,
    python_tool: Optional[PythonTool] = None,
    browser_tool: Optional[SimpleBrowser] = None,
) -> FastAPI:
    cfg = config or ResponsesConfig.from_env()
    if backend is None:
        backend_instance, backend_name = build_backend(cfg)
    else:
        backend_instance = backend
        backend_name = backend_label or cfg.backend
    python_instance = (
        python_tool if python_tool is not None else build_python_tool(cfg)
    )
    browser_instance = (
        browser_tool if browser_tool is not None else build_browser_tool(cfg)
    )

    orchestrator = ResponseOrchestrator(
        backend_instance,
        python_instance,
        browser_instance,
        chunk_size=cfg.stream_chunk_size,
        backend_label=backend_name,
    )

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            yield
        finally:
            await backend_instance.aclose()

    app = FastAPI(lifespan=lifespan)

    @app.post("/v1/responses")
    async def responses_endpoint(request: Request):
        body = await request.json()
        req = ResponsesRequest.model_validate(body)

        if req.stream:

            async def event_generator() -> AsyncGenerator[str, None]:
                queue: asyncio.Queue[str] = asyncio.Queue()

                def emit(event: ResponseEvent) -> None:
                    data = json.dumps(event.model_dump())
                    queue.put_nowait(f"data: {data}\n\n")

                async def run() -> None:
                    try:
                        await orchestrator.run(req, emit)
                    finally:
                        await queue.put("data: [DONE]\n\n")

                task = asyncio.create_task(run())
                try:
                    while True:
                        item = await queue.get()
                        yield item
                        if item.strip() == "data: [DONE]":
                            break
                    await task
                finally:
                    task.cancel()

            return StreamingResponse(
                event_generator(), media_type="text/event-stream"
            )

        events: List[ResponseEvent] = []

        def emit(event: ResponseEvent) -> None:
            events.append(event)

        final_response = await orchestrator.run(req, emit)
        return JSONResponse(final_response.model_dump())

    @app.get("/health")
    async def health() -> Dict[str, Any]:
        return {"ok": True}

    @app.get("/metrics")
    async def metrics() -> Response:
        return Response(latest_metrics(), media_type=CONTENT_TYPE_LATEST)

    return app
