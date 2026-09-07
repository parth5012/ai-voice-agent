"""AssemblyAI streaming STT (v3 universal-streaming).

Docs: https://www.assemblyai.com/docs/universal-streaming
If the account lacks streaming access, use Groq Whisper (REST) instead.
"""
from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator

import websockets

from ..base import BaseSTTProvider, TranscriptResult

_URL = "wss://streaming.assemblyai.com/v3/ws?sample_rate=16000&format_turns=true"


class AssemblyAISTTProvider(BaseSTTProvider):
    name = "assemblyai"

    def __init__(self, api_key: str, sample_rate: int = 16000) -> None:
        if not api_key:
            raise ValueError("ASSEMBLYAI_API_KEY is required for AssemblyAI STT")
        self.api_key = api_key
        self.sample_rate = sample_rate
        self._ws: websockets.ClientConnection | None = None
        self._queue: asyncio.Queue[TranscriptResult] = asyncio.Queue()
        self._task: asyncio.Task | None = None
        self._closed = False

    async def connect(self) -> None:
        self._closed = False
        url = _URL.replace("sample_rate=16000", f"sample_rate={self.sample_rate}")
        self._ws = await websockets.connect(url, additional_headers={"Authorization": self.api_key})
        self._task = asyncio.create_task(self._listen())

    async def _listen(self) -> None:
        assert self._ws is not None
        try:
            async for raw in self._ws:
                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                mtype = msg.get("type", "")
                if mtype in ("Turn", "Begin", "Termination"):
                    text = (msg.get("transcript") or msg.get("turn", {}).get("transcript") or "").strip()
                    if text:
                        await self._queue.put(
                            TranscriptResult(
                                text=text,
                                is_final=(mtype == "Turn" and bool(msg.get("turn_is_formatted", True))),
                            )
                        )
                elif mtype == "Error":
                    await self._queue.put(TranscriptResult(text="", is_final=True, confidence=0.0))
        except Exception:
            if not self._closed:
                await self._queue.put(TranscriptResult(text="", is_final=True, confidence=0.0))

    async def send_audio(self, chunk: bytes) -> None:
        if self._ws is None:
            raise RuntimeError("AssemblyAI STT not connected")
        await self._ws.send(chunk)

    async def recv_transcript(self) -> AsyncIterator[TranscriptResult]:
        while True:
            yield await self._queue.get()

    async def transcribe(self, audio_pcm16: bytes, sample_rate: int = 16000) -> TranscriptResult:
        await self.connect()
        try:
            await self.send_audio(audio_pcm16)
            async for r in self.recv_transcript():
                if r.is_final and r.text:
                    return r
        finally:
            await self.close()
        return TranscriptResult(text="", is_final=True, confidence=0.0)

    async def close(self) -> None:
        self._closed = True
        if self._task:
            self._task.cancel()
            self._task = None
        if self._ws is not None:
            try:
                await self._ws.send(json.dumps({"type": "Terminate"}))
                await self._ws.close()
            except Exception:
                pass
            self._ws = None
