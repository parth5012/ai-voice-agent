"""Keyless STT for demos/tests. Echoes canned text or decodes UTF-8 payload."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator

from ..base import BaseSTTProvider, TranscriptResult


class MockSTTProvider(BaseSTTProvider):
    name = "mock"

    def __init__(self, canned_text: str = "hello from mock mic", **_: object) -> None:
        self.canned_text = canned_text
        self._queue: asyncio.Queue[TranscriptResult] = asyncio.Queue()

    async def connect(self) -> None:
        return None

    async def send_audio(self, chunk: bytes) -> None:
        # Treat small text payloads as typed input (lets CLI/browser demo without a mic).
        text = ""
        try:
            text = chunk.decode("utf-8").strip()
        except UnicodeDecodeError:
            text = ""
        if text and all(32 <= ord(c) < 127 or c in "\n\r\t" for c in text) and len(text) < 500:
            await self._queue.put(TranscriptResult(text=text, is_final=True, confidence=1.0))

    async def recv_transcript(self) -> AsyncIterator[TranscriptResult]:
        while True:
            yield await self._queue.get()

    async def transcribe(self, audio_pcm16: bytes, sample_rate: int = 16000) -> TranscriptResult:
        _ = (sample_rate,)
        if not audio_pcm16:
            return TranscriptResult(text="", is_final=True, confidence=0.0)
        try:
            text = audio_pcm16.decode("utf-8").strip()
            if text and len(text) < 2000:
                return TranscriptResult(text=text, is_final=True, confidence=1.0)
        except UnicodeDecodeError:
            pass
        return TranscriptResult(text=self.canned_text, is_final=True, confidence=1.0)
