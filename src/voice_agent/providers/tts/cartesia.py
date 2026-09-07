"""Cartesia Sonic streaming TTS over WebSocket.

Docs: https://docs.cartesia.ai/api-reference/endpoints/stream-speech-websocket
Sends {"model_id":"sonic-2","transcript":"...","voice":{...},"output_format":{...},"continue":bool}
Receives {"type":"chunk","data":"base64-pcm",...} then {"type":"done"}.
"""
from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Optional

import websockets

from ..base import BaseTTSProvider

_WS_URL = "wss://api.cartesia.ai/tts/websocket?api_key={key}&cartesia_version=2024-06-10"


class CartesiaTTSProvider(BaseTTSProvider):
    name = "cartesia"
    sample_rate = 16000

    def __init__(
        self,
        api_key: str,
        voice_id: str = "a0e99841-438c-4a64-b679-ae501e7d6091",
        model: str = "sonic-2",
        sample_rate: int = 16000,
    ) -> None:
        if not api_key:
            raise ValueError("CARTESIA_API_KEY is required for Cartesia TTS")
        self.api_key = api_key
        self.voice_id = voice_id
        self.model = model
        self.sample_rate = sample_rate

    async def synthesize_stream(
        self, text_stream: AsyncIterator[str], cancel: Optional[asyncio.Event] = None
    ) -> AsyncIterator[bytes]:
        # Buffer incoming LLM tokens into sentence-ish chunks to cut first-audio latency.
        buffer = ""
        sentences: asyncio.Queue[str | None] = asyncio.Queue()

        async def _collect() -> None:
            nonlocal buffer
            async for tok in text_stream:
                if cancel is not None and cancel.is_set():
                    break
                buffer += tok
                while True:
                    idx = max(buffer.rfind(p) for p in ".!?,\n")
                    if idx == -1 or len(buffer[: idx + 1].strip()) < 4:
                        break
                    sentences.put_nowait(buffer[: idx + 1].strip())
                    buffer = buffer[idx + 1 :].lstrip()
            if buffer.strip():
                sentences.put_nowait(buffer.strip())
            sentences.put_nowait(None)

        collector = asyncio.create_task(_collect())
        try:
            async with websockets.connect(_WS_URL.format(key=self.api_key)) as ws:
                context_id = "voice-agent-sample"
                while True:
                    if cancel is not None and cancel.is_set():
                        break
                    item = await sentences.get()
                    if item is None:
                        break
                    if not item:
                        continue
                    await ws.send(
                        json.dumps(
                            {
                                "model_id": self.model,
                                "transcript": item,
                                "voice": {"mode": "id", "id": self.voice_id},
                                "output_format": {
                                    "container": "raw",
                                    "encoding": "pcm_s16le",
                                    "sample_rate": self.sample_rate,
                                },
                                "context_id": context_id,
                                "continue": True,
                            }
                        )
                    )
                    # Drain audio chunks for this sentence (non-blocking wait with timeout).
                    while True:
                        try:
                            raw = await asyncio.wait_for(ws.recv(), timeout=15)
                        except asyncio.TimeoutError:
                            break
                        try:
                            msg = json.loads(raw)
                        except (json.JSONDecodeError, TypeError):
                            continue
                        if msg.get("type") == "chunk":
                            data = msg.get("data") or ""
                            if data:
                                yield base64.b64decode(data)
                        elif msg.get("type") in ("done", "finished"):
                            break
                        if msg.get("done") is True:
                            break
                try:
                    await ws.send(json.dumps({"context_id": context_id, "continue": False}))
                except Exception:
                    pass
        finally:
            if not collector.done():
                collector.cancel()
