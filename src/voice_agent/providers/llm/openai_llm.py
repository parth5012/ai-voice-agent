"""OpenAI LLM (gpt-4o-mini default)."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Optional

from ..base import BaseLLMProvider
from ._openai_compat import stream_openai_compatible


class OpenAILLMProvider(BaseLLMProvider):
    name = "openai"

    def __init__(self, api_key: str, model: str = "gpt-4o-mini") -> None:
        if not api_key:
            raise ValueError("OPENAI_API_KEY is required for OpenAI LLM")
        self.api_key = api_key
        self.model = model

    async def stream_chat(
        self, messages: list[dict], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[str]:
        async for tok in stream_openai_compatible(
            "https://api.openai.com/v1/chat/completions",
            self.api_key,
            self.model,
            messages,
            cancel,
        ):
            yield tok
