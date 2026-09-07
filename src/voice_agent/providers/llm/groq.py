"""Groq LLM (Llama 3.3, ultra-low TTFT) via OpenAI-compatible endpoint."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Optional

from ..base import BaseLLMProvider
from ._openai_compat import stream_openai_compatible


class GroqLLMProvider(BaseLLMProvider):
    name = "groq"

    def __init__(self, api_key: str, model: str = "llama-3.3-70b-versatile") -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is required for Groq LLM")
        self.api_key = api_key
        self.model = model

    async def stream_chat(
        self, messages: list[dict], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[str]:
        async for tok in stream_openai_compatible(
            "https://api.groq.com/openai/v1/chat/completions",
            self.api_key,
            self.model,
            messages,
            cancel,
        ):
            yield tok
