from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any, AsyncIterator, Dict, Protocol

from responses_api.clients.max_client import MaxClient


def _chunk_text(text: str, size: int) -> list[str]:
    return [
        text[i : i + size]
        for i in range(0, len(text), size)
        if text[i : i + size]
    ]


class Backend(Protocol):
    async def complete(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        ...

    async def stream(
        self, payload: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        ...

    async def aclose(self) -> None:
        ...


class MaxBackend:
    def __init__(self, base_url: str, timeout: float) -> None:
        self._client = MaxClient(base_url=base_url, timeout=timeout)

    async def complete(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        return await self._client.create_chat_completion(payload, stream=False)

    async def stream(
        self, payload: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        async with self._client.stream_chat_completion(payload) as response:
            async for line in response.aiter_lines():
                if not line:
                    continue
                if not line.startswith("data:"):
                    continue
                data = line[len("data:") :].strip()
                if not data:
                    continue
                if data == "[DONE]":
                    break
                yield json.loads(data)

    async def aclose(self) -> None:
        await self._client.aclose()


class StubBackend:
    def __init__(self, text: str, *, chunk_size: int = 40) -> None:
        self._text = text
        self._chunk_size = max(1, chunk_size)

    async def complete(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        created = int(time.time())
        message = {
            "role": "assistant",
            "content": self._text,
        }
        prompt_tokens = sum(
            len(str(msg.get("content", "")).split())
            for msg in payload.get("messages", [])
        )
        completion_tokens = max(1, len(self._text.split()))
        usage = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        }
        return {
            "id": f"chatcmpl-stub-{uuid.uuid4().hex}",
            "created": created,
            "model": payload.get("model", "stub-model"),
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": usage,
        }

    async def stream(
        self, payload: Dict[str, Any]
    ) -> AsyncIterator[Dict[str, Any]]:
        for chunk in _chunk_text(self._text, self._chunk_size):
            yield {
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": chunk},
                        "finish_reason": None,
                    }
                ]
            }
            await asyncio.sleep(0)
        prompt_tokens = sum(
            len(str(msg.get("content", "")).split())
            for msg in payload.get("messages", [])
        )
        completion_tokens = max(1, len(self._text.split()))
        yield {
            "choices": [
                {
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }
            ],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }

    async def aclose(self) -> None:
        return None
