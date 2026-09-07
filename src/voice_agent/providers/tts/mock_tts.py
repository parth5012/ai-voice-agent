"""Keyless TTS for demos/tests. Emits short 440Hz PCM16 beeps per sentence."""
from __future__ import annotations

import asyncio
import math
import struct
from collections.abc import AsyncIterator
from typing import Optional

from ..base import BaseTTSProvider


def _beep(seconds: float = 0.25, sample_rate: int = 16000, freq: float = 440.0) -> bytes:
    n = int(seconds * sample_rate)
    out = bytearray()
    for i in range(n):
        s = int(8000 * math.sin(2 * math.pi * freq * i / sample_rate))
        out += struct.pack("<h", s)
    return bytes(out)


class MockTTSProvider(BaseTTSProvider):
    name = "mock"
    sample_rate = 16000

    async def synthesize_stream(
        self, text_stream: AsyncIterator[str], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[bytes]:
        async for text in text_stream:
            if cancel is not None and cancel.is_set():
                break
            if text.strip():
                yield _beep(0.2, self.sample_rate)
                await asyncio.sleep(0.01)
