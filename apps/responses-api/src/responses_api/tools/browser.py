from __future__ import annotations

import html
import os
import re
from dataclasses import dataclass
from typing import List

import httpx

from responses_api.core.types import (
    TextContentItem,
    WebSearchActionSearch,
    WebSearchCallItem,
)

DUCKDUCKGO_URL = "https://duckduckgo.com/html/"
USER_AGENT = os.environ.get(
    "BROWSER_USER_AGENT",
    "Mozilla/5.0 (compatible; max-gpt-oss-mxfp4/1.0; +https://github.com)",
)


@dataclass
class SearchResult:
    title: str
    url: str
    snippet: str


class SimpleBrowser:
    def __init__(self, timeout: float = 15.0) -> None:
        self._timeout = timeout

    async def search(
        self, query: str, max_results: int = 3
    ) -> List[SearchResult]:
        params = {"q": query, "ia": "web"}
        async with httpx.AsyncClient(
            timeout=self._timeout, headers={"User-Agent": USER_AGENT}
        ) as client:
            response = await client.get(DUCKDUCKGO_URL, params=params)
            response.raise_for_status()
        html_text = response.text
        pattern = re.compile(
            (
                r'<a rel="nofollow" class="result__a"'
                r' href="(?P<link>[^"]+)">(?P<title>.*?)</a>.*?<a'
                r' class="result__snippet">(?P<snippet>.*?)</a>'
            ),
            re.DOTALL,
        )
        results: List[SearchResult] = []
        for match in pattern.finditer(html_text):
            title = html.unescape(re.sub(r"<.*?>", "", match.group("title")))
            snippet = html.unescape(
                re.sub(r"<.*?>", "", match.group("snippet"))
            )
            url = html.unescape(match.group("link"))
            results.append(SearchResult(title=title, url=url, snippet=snippet))
            if len(results) >= max_results:
                break
        return results

    async def to_response_item(self, call_id: str, query: str):
        results = await self.search(query)
        if results:
            top = results[0]
            summary = [
                TextContentItem(type="text", text=f"{top.title}: {top.snippet}")
            ]
        else:
            summary = [TextContentItem(type="text", text="No results found.")]
        return (
            WebSearchCallItem(
                id=call_id,
                status="completed",
                action=WebSearchActionSearch(type="search", query=query),
            ),
            summary,
        )
