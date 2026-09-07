"""Shared SSE helper for OpenAI-compatible chat APIs (Groq + OpenAI)."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Optional

import httpx


async def stream_openai_compatible(
    url: str,
    api_key: str,
    model: str,
    messages: list[dict],
    cancel: Optional[asyncio.Event],
    extra_headers: dict | None = None,
    temperature: float = 0.6,
) -> AsyncIterator[str]:
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    if extra_headers:
        headers.update(extra_headers)
    payload = {"model": model, "messages": messages, "stream": True, "temperature": temperature}
    async with httpx.AsyncClient(timeout=60) as client:
        async with client.stream("POST", url, headers=headers, json=payload) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if cancel is not None and cancel.is_set():
                    break
                line = line.strip()
                if not line or not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue
                delta = ((obj.get("choices") or [{}])[0].get("delta") or {}).get("content") or ""
                if delta:
                    yield delta
