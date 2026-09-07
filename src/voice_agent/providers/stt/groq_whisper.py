"""Chunked transcription via Groq Whisper (OpenAI-compatible REST).

Good fallback when no streaming STT key is available but a Groq key is.
Sends a WAV-in-memory to /openai/v1/audio/transcriptions.
"""
from __future__ import annotations

import io
import struct
import wave

import httpx

from ..base import BaseSTTProvider, TranscriptResult


def pcm16_to_wav(pcm: bytes, sample_rate: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(sample_rate)
        w.writeframes(pcm if pcm else struct.pack("<h", 0))
    return buf.getvalue()


class GroqWhisperSTTProvider(BaseSTTProvider):
    name = "groq_whisper"

    def __init__(self, api_key: str, model: str = "whisper-large-v3-turbo") -> None:
        if not api_key:
            raise ValueError("GROQ_API_KEY is required for Groq Whisper STT")
        self.api_key = api_key
        self.model = model

    async def transcribe(self, audio_pcm16: bytes, sample_rate: int = 16000) -> TranscriptResult:
        if not audio_pcm16:
            return TranscriptResult(text="", is_final=True, confidence=0.0)
        wav = pcm16_to_wav(audio_pcm16, sample_rate)
        async with httpx.AsyncClient(timeout=60) as client:
            resp = await client.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                files={"file": ("audio.wav", wav, "audio/wav")},
                data={"model": self.model, "response_format": "json"},
            )
            resp.raise_for_status()
            text = (resp.json().get("text") or "").strip()
            return TranscriptResult(text=text, is_final=True, confidence=1.0)
