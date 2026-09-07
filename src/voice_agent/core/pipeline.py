"""Pipeline: STT -> LLM -> TTS with barge-in support."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field

from ..config import Settings
from ..providers.base import BaseLLMProvider, BaseSTTProvider, BaseTTSProvider
from ..providers.factory import create_llm, create_stt, create_tts
from .audio import token_to_sentence_stream


@dataclass
class TurnResult:
    transcript: str = ""
    reply_text: str = ""
    audio_bytes: bytes = b""


class VoicePipeline:
    """Turn-based orchestrator. Streaming server calls hooks for live updates."""

    def __init__(
        self,
        settings: Settings,
        stt: BaseSTTProvider | None = None,
        llm: BaseLLMProvider | None = None,
        tts: BaseTTSProvider | None = None,
    ) -> None:
        self.settings = settings
        self.stt = stt or create_stt(settings)
        self.llm = llm or create_llm(settings)
        self.tts = tts or create_tts(settings)
        self.history: list[dict] = [
            {"role": "system", "content": settings.system_prompt},
        ]

    async def text_turn(
        self,
        user_text: str,
        cancel: asyncio.Event | None = None,
        on_token: Callable[[str], None] | None = None,
        on_audio: Callable[[bytes], None] | None = None,
    ) -> TurnResult:
        """Text in -> streamed LLM -> streamed TTS. Used by CLI + tests + text-mode WS."""
        result = TurnResult(transcript=user_text)
        if not user_text.strip():
            return result
        self.history.append({"role": "user", "content": user_text})
        cancel = cancel or asyncio.Event()

        async def _tokens() -> AsyncIterator[str]:
            async for tok in self.llm.stream_chat(self.history, cancel=cancel):
                if cancel.is_set():
                    break
                result.reply_text += tok
                if on_token:
                    on_token(tok)
                yield tok

        chunks: list[bytes] = []
        async for audio in self.tts.synthesize_stream(
            token_to_sentence_stream(_tokens()), cancel=cancel
        ):
            if cancel.is_set():
                break
            chunks.append(audio)
            if on_audio:
                on_audio(audio)
        result.audio_bytes = b"".join(chunks)
        if result.reply_text.strip():
            self.history.append({"role": "assistant", "content": result.reply_text.strip()})
        return result

    async def audio_turn(
        self, audio_pcm16: bytes, cancel: asyncio.Event | None = None, **kwargs
    ) -> TurnResult:
        """PCM in -> STT.transcribe -> text_turn. For push-to-talk / REST STT."""
        stt_result = await self.stt.transcribe(audio_pcm16, self.settings.sample_rate)
        if not stt_result.text or stt_result.text == "__UTTERANCE_END__":
            return TurnResult(transcript="")
        return await self.text_turn(stt_result.text, cancel=cancel, **kwargs)

    def describe(self) -> dict:
        return {
            "stt": self.stt.name,
            "llm": self.llm.name,
            "tts": self.tts.name,
            "sample_rate": self.settings.sample_rate,
        }
