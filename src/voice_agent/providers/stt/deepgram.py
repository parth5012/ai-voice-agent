"""Deepgram Nova streaming STT (WebSocket, no heavy SDK).

Docs: https://developers.deepgram.com/docs/listen-streaming
URL: wss://api.deepgram.com/v1/listen?model=nova-3&encoding=linear16&sample_rate=16000&channels=1&interim_results=true&endpointing=300&utterance_end_ms=1000
Auth: Token <DEEPGRAM_API_KEY>
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from urllib.parse import urlencode

import websockets

from ..base import BaseSTTProvider, TranscriptResult


class DeepgramSTTProvider(BaseSTTProvider):
    name = "deepgram"

    def __init__(
        self,
        api_key: str,
        model: str = "nova-3",
        sample_rate: int = 16000,
        endpointing_ms: int = 300,
    ) -> None:
        if not api_key:
            raise ValueError("DEEPGRAM_API_KEY is required for Deepgram STT")
        self.api_key = api_key
        self.model = model
        self.sample_rate = sample_rate
        self.endpointing_ms = endpointing_ms
        self._ws: websockets.ClientConnection | None = None
        self._recv_queue: asyncio.Queue[TranscriptResult] = asyncio.Queue()
        self._listen_task: asyncio.Task | None = None
        self._closed = False

    def _url(self) -> str:
        qs = urlencode(
            {
                "model": self.model,
                "encoding": "linear16",
                "sample_rate": self.sample_rate,
                "channels": 1,
                "interim_results": "true",
                "endpointing": str(self.endpointing_ms),
                "utterance_end_ms": "1000",
                "smart_format": "true",
            }
        )
        return f"wss://api.deepgram.com/v1/listen?{qs}"

    async def connect(self) -> None:
        self._closed = False
        self._ws = await websockets.connect(
            self._url(), additional_headers={"Authorization": f"Token {self.api_key}"}
        )
        self._listen_task = asyncio.create_task(self._listen_loop())

    async def _listen_loop(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if msg.get("type") == "Results":
                    alt = (msg.get("channel") or {}).get("alternatives", [{}])[0]
                    text = (alt.get("transcript") or "").strip()
                    if not text:
                        continue
                    await self._recv_queue.put(
                        TranscriptResult(
                            text=text,
                            is_final=bool(msg.get("is_final")),
                            confidence=float(alt.get("confidence") or 0.0),
                        )
                    )
                elif msg.get("type") == "UtteranceEnd":
                    await self._recv_queue.put(TranscriptResult(text="__UTTERANCE_END__", is_final=True))
        except Exception:
            if not self._closed:
                await self._recv_queue.put(TranscriptResult(text="", is_final=True, confidence=0.0))

    async def send_audio(self, chunk: bytes) -> None:
        if self._ws is None:
            raise RuntimeError("Deepgram STT not connected — call connect() first")
        await self._ws.send(chunk)

    async def recv_transcript(self) -> AsyncIterator[TranscriptResult]:
        while True:
            yield await self._recv_queue.get()

    async def transcribe(self, audio_pcm16: bytes, sample_rate: int = 16000) -> TranscriptResult:
        """One-shot helper: open a temp stream, send all audio, wait for first final."""
        await self.connect()
        try:
            await self.send_audio(audio_pcm16)
            async for r in self.recv_transcript():
                if r.is_final and r.text and r.text != "__UTTERANCE_END__":
                    return r
        finally:
            await self.close()
        return TranscriptResult(text="", is_final=True, confidence=0.0)

    async def close(self) -> None:
        self._closed = True
        if self._listen_task:
            self._listen_task.cancel()
            self._listen_task = None
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "CloseStream"}))
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
