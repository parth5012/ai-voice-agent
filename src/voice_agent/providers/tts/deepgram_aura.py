"""Deepgram Aura streaming TTS (simplest unified-billing option).

REST speak: POST https://api.deepgram.com/v1/speak?model=aura-asteria-en&encoding=linear16&sample_rate=16000
Streams raw PCM back. We call it per sentence chunk for low latency.
"""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from typing import Optional
from urllib.parse import urlencode

import httpx

from ..base import BaseTTSProvider


class DeepgramTTSProvider(BaseTTSProvider):
    name = "deepgram"
    sample_rate = 16000

    def __init__(
        self, api_key: str, voice: str = "aura-asteria-en", sample_rate: int = 16000
    ) -> None:
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is required for Deepgram TTS")
        self.api_key = api_key
        self.voice = voice
        self.sample_rate = sample_rate

    def _url(self) -> str:
        qs = urlencode(
            {"model": self.voice, "encoding": "linear16", "sample_rate": self.sample_rate}
        )
        return f"https://api.deepgram.com/v1/speak?{qs}"

    async def synthesize_stream(
        self, text_stream: AsyncIterator[str], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[bytes]:
        buffer = ""
        async with httpx.AsyncClient(timeout=60) as client:
            async for tok in text_stream:
                if cancel is not None and cancel.is_set():
                    break
                buffer += tok
                if len(buffer.strip()) >= 40 or any(p in tok for p in ".!?\n"):
                    chunk = buffer.strip()
                    buffer = ""
                    if chunk:
                        async with client.stream(
                            "POST",
                            self._url(),
                            headers={
                                "Authorization": f"Token {self.api_key}",
                                "Content-Type": "application/json",
                            },
                            json={"text": chunk},
                        ) as resp:
                            resp.raise_for_status()
                            async for b in resp.aiter_bytes(4096):
                                if cancel is not None and cancel.is_set():
                                    break
                                yield b
            if buffer.strip() and not (cancel is not None and cancel.is_set()):
                async with client.stream(
                    "POST",
                    self._url(),
                    headers={
                        "Authorization": f"Token {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json={"text": buffer.strip()},
                ) as resp:
                    resp.raise_for_status()
                    async for b in resp.aiter_bytes(4096):
                        yield b
