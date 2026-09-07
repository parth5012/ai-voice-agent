"""Pipeline tests with keyless mock providers (no network)."""
import asyncio

import pytest

from voice_agent.config import Settings
from voice_agent.core.audio import is_speech, rms_energy, split_sentences, token_to_sentence_stream
from voice_agent.core.pipeline import VoicePipeline


def test_split_sentences():
    assert split_sentences("Hello world. How are you? Fine!") == [
        "Hello world.",
        "How are you?",
        "Fine!",
    ]


def test_energy_vad_silence_vs_tone():
    import math
    import struct

    silence = b"\x00\x00" * 160
    assert rms_energy(silence) == 0.0
    assert not is_speech(silence)
    tone = struct.pack("<160h", * [int(5000 * math.sin(i / 10)) for i in range(160)])
    assert is_speech(tone)


@pytest.mark.asyncio
async def test_token_to_sentence_stream():
    async def toks():
        for t in ["Hello ", "world. ", "How are ", "you?"]:
            yield t

    out = [s async for s in token_to_sentence_stream(toks())]
    assert "".join(out).strip() != ""
    assert any("Hello" in s for s in out)


@pytest.mark.asyncio
async def test_text_turn_mock_end_to_end():
    s = Settings(stt_provider="mock", llm_provider="echo", tts_provider="mock")
    pipe = VoicePipeline(s)
    tokens: list[str] = []
    audios: list[bytes] = []
    result = await pipe.text_turn(
        "hello there", on_token=tokens.append, on_audio=audios.append
    )
    assert "hello there" in result.reply_text.lower()
    assert tokens, "expected streamed LLM tokens"
    assert result.audio_bytes, "expected mock TTS audio"
    assert audios


@pytest.mark.asyncio
async def test_empty_text_short_circuits():
    s = Settings(stt_provider="mock", llm_provider="echo", tts_provider="mock")
    pipe = VoicePipeline(s)
    result = await pipe.text_turn("   ")
    assert result.reply_text == "" and result.audio_bytes == b""


@pytest.mark.asyncio
async def test_barge_in_cancels_llm():
    s = Settings(stt_provider="mock", llm_provider="echo", tts_provider="mock")
    pipe = VoicePipeline(s)
    cancel = asyncio.Event()
    cancel.set()  # pre-cancelled simulates barge-in
    result = await pipe.text_turn("hello", cancel=cancel)
    assert result.reply_text == "" or result.audio_bytes == b""
