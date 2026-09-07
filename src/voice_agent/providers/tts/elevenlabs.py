"""ElevenLabs streaming TTS (Turbo v2.5 WebSocket).

Docs: wss://api.elevenlabs.io/v1/text-to-speech/{voice_id}/stream-input?model_id=eleven_turbo_v2_5&output_format=pcm_16000
"""
from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Optional

import websockets

from ..base import BaseTTSProvider


class ElevenLabsTTSProvider(BaseTTSProvider):
    name = "elevenlabs"
    sample_rate = 16000

    def __init__(
        self, api_key: str, voice_id: str = "pNInz6obpgDQGcFmaJgB", model: str = "eleven_turbo_v2_5"
    ) -> None:
        if not api_key:
            raise ValueError("ELEVENLABS_API_KEY is required for ElevenLabs TTS")
        self.api_key = api_key
        self.voice_id = voice_id
        self.model = model

    async def synthesize_stream(
        self, text_stream: AsyncIterator[str], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[bytes]:
        url = (
            f"wss://api.elevenlabs.io/v1/text-to-speech/{self.voice_id}/stream-input"
            f"?model_id={self.model}&output_format=pcm_16000"
        )
        async with websockets.connect(url, additional_headers={"xi-api-key": self.api_key}) as ws:
            await ws.send(
                json.dumps({"text": " ", "voice_settings": {"stability": 0.5, "similarity_boost": 0.75}})
            )

            async def _feed() -> None:
                async for tok in text_stream:
                    if cancel is not None and cancel.is_set():
                        break
                    if tok:
                        await ws.send(json.dumps({"text": tok}))
                try:
                    await ws.send(json.dumps({"text": ""}))
                except Exception:
                    pass

            feeder = asyncio.create_task(_feed())
            try:
                async for raw in ws:
                    if cancel is not None and cancel.is_set():
                        break
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    audio_b64 = msg.get("audio") or ""
                    if audio_b64:
                        yield base64.b64decode(audio_b64)
                    if msg.get("isFinal"):
                        break
            finally:
                if not feeder.done():
                    feeder.cancel()
