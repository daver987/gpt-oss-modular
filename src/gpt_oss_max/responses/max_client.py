from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, AsyncGenerator, Dict, Optional

import httpx

DEFAULT_UPSTREAM = os.environ.get("MAX_UPSTREAM", "http://127.0.0.1:8000")
DEFAULT_TIMEOUT = float(os.environ.get("REQUEST_TIMEOUT", "300"))


class MaxClient:
    def __init__(
        self, base_url: str = DEFAULT_UPSTREAM, timeout: float = DEFAULT_TIMEOUT
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._client: Optional[httpx.AsyncClient] = None

    async def __aenter__(self) -> "MaxClient":
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        await self.aclose()

    async def aclient(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(timeout=self.timeout)
        return self._client

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def create_chat_completion(
        self,
        payload: Dict[str, Any],
        *,
        stream: bool = False,
    ) -> Any:
        client = await self.aclient()
        if stream:
            response = await client.post(
                f"{self.base_url}/v1/chat/completions",
                json={**payload, "stream": True},
                headers={"accept": "text/event-stream"},
            )
            response.raise_for_status()
            return response
        response = await client.post(
            f"{self.base_url}/v1/chat/completions",
            json=payload,
        )
        response.raise_for_status()
        return response.json()

    @asynccontextmanager
    async def stream_chat_completion(
        self,
        payload: Dict[str, Any],
    ) -> AsyncGenerator[httpx.Response, None]:
        response = await self.create_chat_completion(payload, stream=True)
        try:
            yield response
        finally:
            await response.aclose()
