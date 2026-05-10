from __future__ import annotations

import json
import os
import urllib.request
from typing import Any


class TavilyScout:
    """Small Tavily HTTP adapter used by the Scout FSM node."""

    def __init__(self, *, api_key: str | None = None, timeout_seconds: float = 20.0) -> None:
        self.api_key = api_key if api_key is not None else os.getenv("TAVILY_API_KEY")
        self.timeout_seconds = timeout_seconds

    def search(self, query: str, max_results: int) -> list[dict[str, Any]]:
        if not self.api_key:
            raise RuntimeError("TAVILY_API_KEY is required for Scout")
        payload = {
            "query": query,
            "max_results": max_results,
            "include_answer": False,
            "include_raw_content": False,
        }
        request = urllib.request.Request(
            "https://api.tavily.com/search",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=self.timeout_seconds) as response:
            data = json.loads(response.read().decode("utf-8"))
        return [
            {
                "provider": "tavily",
                "title": item.get("title"),
                "url": item.get("url"),
                "content": item.get("content", ""),
            }
            for item in data.get("results", [])
        ]


def scout_web(
    queries: list[str],
    trace: Any,
    *,
    max_results_per_query: int = 3,
) -> list[dict[str, Any]]:
    """Search implementation context through Tavily.

    Provider failures are recorded in trace and folded into the scout context so
    local tracing survives external API trouble.
    """

    active_scout = TavilyScout()
    results: list[dict[str, Any]] = []
    for query in queries:
        try:
            query_results = active_scout.search(query, max_results_per_query)
        except Exception as exc:
            query_results = [
                {
                    "provider": "tavily",
                    "title": "search_error",
                    "url": "",
                    "content": f"Scout query failed: {exc}",
                    "error": str(exc),
                }
            ]
            trace.event("tavily_scout_failed", provider="tavily", query=query, error=str(exc))
        trace.tool_call(
            "tavily_scout",
            {"provider": "tavily", "query": query},
            query_results,
            max_results=max_results_per_query,
        )
        results.extend(query_results)
    return results


def summarize_scout_results(results: list[dict[str, Any]]) -> str:
    if not results:
        return "No Tavily results returned. Synthesis must explicitly account for low scout confidence."
    lines = []
    for index, item in enumerate(results, start=1):
        lines.append(
            f"{index}. {item.get('title', 'Untitled')} ({item.get('url', 'no url')}): "
            f"{item.get('content', '')[:700]}"
        )
    return "\n".join(lines)
