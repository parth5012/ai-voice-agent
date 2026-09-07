"""Audio + text helpers: energy VAD, sentence chunking, PCM utils."""
from __future__ import annotations

import re
import struct

_SENTENCE_END = re.compile(r"(.+?[.!?]+[\s$]|.{40,60}?,[\s$])", re.DOTALL)


def rms_energy(pcm16: bytes) -> float:
    if not pcm16:
        return 0.0
    n = len(pcm16) // 2
    samples = struct.unpack(f"<{n}h", pcm16[: n * 2])
    return (sum(s * s for s in samples) / max(n, 1)) ** 0.5


def is_speech(pcm16: bytes, threshold: float = 500.0) -> bool:
    """Tiny energy-based VAD fallback (provider endpointing preferred)."""
    return rms_energy(pcm16) > threshold


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


async def token_to_sentence_stream(token_stream):
    """Buffer LLM tokens into sentence chunks for early TTS start."""
    buf = ""
    async for tok in token_stream:
        buf += tok
        sentences = split_sentences(buf)
        if len(sentences) > 1:
            for s in sentences[:-1]:
                yield s + " "
            buf = sentences[-1]
        elif len(buf) > 120:
            yield buf
            buf = ""
    if buf.strip():
        yield buf
