from __future__ import annotations

import json
from typing import Any, Dict, List, Sequence

from openai_harmony import ReasoningEffort, SystemContent

from responses_api.core.types import (
    CodeInterpreterCallItem,
    FunctionCallItem,
    FunctionCallOutputItem,
    Item,
    ResponsesRequest,
    TextContentItem,
    WebSearchCallItem,
)


def _content_to_parts(content: Any) -> List[Dict[str, Any]]:
    if isinstance(content, str):
        return [{"type": "text", "text": content}]

    parts: List[Dict[str, Any]] = []
    if isinstance(content, list):
        for item in content:
            if isinstance(item, TextContentItem):
                parts.append(item.model_dump(exclude_none=True))
            elif hasattr(item, "model_dump"):
                parts.append(item.model_dump(exclude_none=True))
    return parts


def _build_system_message(
    req: ResponsesRequest,
    *,
    allow_browser: bool,
    allow_code_interpreter: bool,
) -> Dict[str, Any] | None:
    base_content: SystemContent | None = None

    if isinstance(req.instructions, dict):
        try:
            base_content = SystemContent.model_validate(req.instructions)
        except Exception:
            base_content = SystemContent.new()
    else:
        base_content = SystemContent.new()

    reasoning_cfg = getattr(req, "reasoning", None)
    if reasoning_cfg and reasoning_cfg.effort:
        effort = reasoning_cfg.effort
        if isinstance(effort, str):
            try:
                base_content = base_content.with_reasoning_effort(
                    ReasoningEffort[effort.upper()]
                )
            except KeyError:
                pass
        elif isinstance(effort, ReasoningEffort):
            base_content = base_content.with_reasoning_effort(effort)

    if allow_browser:
        base_content = base_content.with_browser_tool()
    if allow_code_interpreter:
        base_content = base_content.with_python_tool()

    content_dict = base_content.model_dump(mode="json")
    parts: List[Dict[str, Any]] = [{"type": "system_content", **content_dict}]

    if isinstance(req.instructions, str):
        stripped = req.instructions.strip()
        if stripped:
            parts.append({"type": "text", "text": stripped})

    if not parts:
        return None

    return {"role": "system", "content": parts}


def request_to_messages(
    req: ResponsesRequest,
    *,
    allow_browser: bool,
    allow_code_interpreter: bool,
) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    system_message = _build_system_message(
        req,
        allow_browser=allow_browser,
        allow_code_interpreter=allow_code_interpreter,
    )
    if system_message:
        messages.append(system_message)

    if isinstance(req.input, str):
        entries: Sequence[Any] = [Item(role="user", content=req.input)]
    else:
        entries = req.input

    for entry in entries:
        if isinstance(entry, Item):
            messages.append(
                {
                    "role": entry.role,
                    "content": _content_to_parts(entry.content),
                }
            )
        elif isinstance(entry, FunctionCallItem):
            messages.append(
                {
                    "role": "assistant",
                    "tool_calls": [
                        {
                            "id": entry.call_id,
                            "type": "function",
                            "function": {
                                "name": entry.name,
                                "arguments": entry.arguments,
                            },
                        }
                    ],
                    "content": None,
                }
            )
        elif isinstance(entry, FunctionCallOutputItem):
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": entry.call_id,
                    "content": entry.output,
                }
            )
        elif isinstance(entry, CodeInterpreterCallItem):
            messages.append(
                {
                    "role": "assistant",
                    "content": _content_to_parts(entry.code or ""),
                }
            )
        elif isinstance(entry, WebSearchCallItem):
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps(entry.action.model_dump()),
                }
            )
    return messages


def tools_payload(
    tools: List[Any],
    *,
    allow_browser: bool,
    allow_code_interpreter: bool,
) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for tool in tools:
        from .types import CodeInterpreterToolConfig, FunctionToolDefinition

        if isinstance(tool, FunctionToolDefinition):
            payload.append(
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description or "",
                        "parameters": tool.parameters,
                    },
                }
            )
        elif isinstance(tool, CodeInterpreterToolConfig):
            if allow_code_interpreter:
                payload.append({"type": "code_interpreter"})
        else:
            if allow_browser:
                payload.append({"type": "web_search"})
    return payload
