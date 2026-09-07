"""Abstract provider interfaces + shared event models."""
from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import AsyncIterator, Optional


@dataclass
class TranscriptResult:
    text: str
    is_final: bool = True
    confidence: float = 1.0


class BaseSTTProvider(ABC):
    """Speech-to-text. Streaming providers implement connect/send/recv; REST ones transcribe()."""

    name: str = "base"

    async def connect(self) -> None:
        return None

    async def send_audio(self, chunk: bytes) -> None:
        raise NotImplementedError

    async def recv_transcript(self) -> AsyncIterator[TranscriptResult]:
        raise NotImplementedError
        yield  # pragma: no cover - keeps this an async generator

    async def transcribe(self, audio_pcm16: bytes, sample_rate: int = 16000) -> TranscriptResult:
        raise NotImplementedError

    async def close(self) -> None:
        return None


class BaseLLMProvider(ABC):
    name: str = "base"

    @abstractmethod
    def stream_chat(
        self, messages: list[dict], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[str]:
        raise NotImplementedError
        yield  # pragma: no cover


class BaseTTSProvider(ABC):
    name: str = "base"
    sample_rate: int = 16000

    async def connect(self) -> None:
        return None

    @abstractmethod
    def synthesize_stream(
        self, text_stream: AsyncIterator[str], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[bytes]:
        raise NotImplementedError
        yield  # pragma: no cover

    async def synthesize(self, text: str, cancel: Optional[asyncio.Event] = None) -> bytes:
        async def _single() -> AsyncIterator[str]:
            yield text

        chunks: list[bytes] = []
        async for c in self.synthesize_stream(_single(), cancel=cancel):
            chunks.append(c)
        return b"".join(chunks)

    async def close(self) -> None:
        return None
