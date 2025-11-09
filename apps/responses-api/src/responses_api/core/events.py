from __future__ import annotations

from typing import Literal, Optional, Union

from pydantic import BaseModel

from responses_api.core.types import (
    CodeInterpreterCallItem,
    CodeInterpreterOutputImage,
    CodeInterpreterOutputLogs,
    FunctionCallItem,
    FunctionCallOutputItem,
    Item,
    ReasoningItem,
    ReasoningTextContentItem,
    ResponseObject,
    TextContentItem,
    WebSearchCallItem,
)


class ResponseEvent(BaseModel):
    sequence_number: Optional[int] = 1


class ResponseCreatedEvent(ResponseEvent):
    type: Literal["response.created"] = "response.created"
    response: ResponseObject


class ResponseCompletedEvent(ResponseEvent):
    type: Literal["response.completed"] = "response.completed"
    response: ResponseObject


class ResponseOutputTextDelta(ResponseEvent):
    type: Literal["response.output_text.delta"] = "response.output_text.delta"
    item_id: str
    output_index: int = 0
    content_index: int = 0
    delta: str = ""
    logprobs: list = []


class ResponseOutputItemAdded(ResponseEvent):
    type: Literal["response.output_item.added"] = "response.output_item.added"
    output_index: int = 0
    item: Union[
        Item,
        ReasoningItem,
        FunctionCallItem,
        WebSearchCallItem,
        CodeInterpreterCallItem,
        FunctionCallOutputItem,
    ]


class ResponseOutputItemDone(ResponseEvent):
    type: Literal["response.output_item.done"] = "response.output_item.done"
    output_index: int = 0
    item: Union[
        Item,
        ReasoningItem,
        FunctionCallItem,
        WebSearchCallItem,
        CodeInterpreterCallItem,
        FunctionCallOutputItem,
    ]


class ResponseContentPartAdded(ResponseEvent):
    type: Literal["response.content_part.added"] = "response.content_part.added"
    item_id: str
    output_index: int = 0
    content_index: int = 0
    part: Union[TextContentItem, ReasoningTextContentItem]


class ResponseContentPartDone(ResponseEvent):
    type: Literal["response.content_part.done"] = "response.content_part.done"
    item_id: str
    output_index: int = 0
    content_index: int = 0
    part: Union[TextContentItem, ReasoningTextContentItem]


class ResponseOutputTextDone(ResponseEvent):
    type: Literal["response.output_text.done"] = "response.output_text.done"
    item_id: str
    output_index: int = 0
    content_index: int = 0
    text: str = ""
    logprobs: list = []


class ResponseCodeInterpreterCallCodeDelta(ResponseEvent):
    type: Literal["response.code_interpreter_call_code.delta"] = (
        "response.code_interpreter_call_code.delta"
    )
    output_index: int = 0
    item_id: str
    delta: str = ""
    code_output: Optional[
        Union[CodeInterpreterOutputLogs, CodeInterpreterOutputImage]
    ] = None


class ResponseCodeInterpreterCallCodeDone(ResponseEvent):
    type: Literal["response.code_interpreter_call_code.done"] = (
        "response.code_interpreter_call_code.done"
    )
    output_index: int = 0
    item_id: str
    code: str = ""
    outputs: Optional[
        list[Union[CodeInterpreterOutputLogs, CodeInterpreterOutputImage]]
    ] = None


__all__ = [
    "ResponseEvent",
    "ResponseCreatedEvent",
    "ResponseCompletedEvent",
    "ResponseOutputTextDelta",
    "ResponseOutputItemAdded",
    "ResponseOutputItemDone",
    "ResponseContentPartAdded",
    "ResponseContentPartDone",
    "ResponseOutputTextDone",
    "ResponseCodeInterpreterCallCodeDelta",
    "ResponseCodeInterpreterCallCodeDone",
]
