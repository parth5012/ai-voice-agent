"""Keyless LLM for demos/tests. Streams the reply back word-by-word."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Optional

from ..base import BaseLLMProvider


class EchoLLMProvider(BaseLLMProvider):
    name = "echo"

    async def stream_chat(
        self, messages: list[dict], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[str]:
        user_text = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                user_text = str(m.get("content", ""))
                break
        reply = f"You said: {user_text}" if user_text else "Hello! Mock LLM is ready."
        for word in reply.split(" "):
            if cancel is not None and cancel.is_set():
                break
            yield word + " "
            await asyncio.sleep(0.01)
