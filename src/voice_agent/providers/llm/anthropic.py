"""Anthropic Messages streaming (SSE)."""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Optional

import httpx

from ..base import BaseLLMProvider


class AnthropicLLMProvider(BaseLLMProvider):
    name = "anthropic"

    def __init__(self, api_key: str, model: str = "claude-3-5-haiku-latest") -> None:
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY is required for Anthropic LLM")
        self.api_key = api_key
        self.model = model

    async def stream_chat(
        self, messages: list[dict], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[str]:
        system = "\n".join(m.get("content", "") for m in messages if m.get("role") == "system")
        non_system = [
            {"role": m["role"], "content": m.get("content", "")}
            for m in messages
            if m.get("role") in ("user", "assistant")
        ]
        payload: dict = {
            "model": self.model,
            "max_tokens": 300,
            "stream": True,
            "messages": non_system or [{"role": "user", "content": "Hello"}],
        }
        if system:
            payload["system"] = system
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        async with httpx.AsyncClient(timeout=60) as client:
            async with client.stream(
                "POST", "https://api.anthropic.com/v1/messages", headers=headers, json=payload
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if cancel is not None and cancel.is_set():
                        break
                    line = line.strip()
                    if not line.startswith("data:"):
                        continue
                    try:
                        obj = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if obj.get("type") == "content_block_delta":
                        text = ((obj.get("delta") or {}).get("text")) or ""
                        if text:
                            yield text
