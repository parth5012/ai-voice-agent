"""Factory: instantiate STT/LLM/TTS adapters from Settings (env-driven switching)."""
from __future__ import annotations

from ..config import Settings
from .base import BaseLLMProvider, BaseSTTProvider, BaseTTSProvider
from .llm.anthropic import AnthropicLLMProvider
from .llm.echo import EchoLLMProvider
from .llm.groq import GroqLLMProvider
from .llm.openai_llm import OpenAILLMProvider
from .stt.assemblyai import AssemblyAISTTProvider
from .stt.deepgram import DeepgramSTTProvider
from .stt.groq_whisper import GroqWhisperSTTProvider
from .stt.mock_stt import MockSTTProvider
from .tts.cartesia import CartesiaTTSProvider
from .tts.deepgram_aura import DeepgramTTSProvider
from .tts.elevenlabs import ElevenLabsTTSProvider
from .tts.mock_tts import MockTTSProvider


def create_stt(settings: Settings) -> BaseSTTProvider:
    name = settings.stt_provider
    if name == "deepgram":
        return DeepgramSTTProvider(
            api_key=settings.deepgram_key, model=settings.stt_model, sample_rate=settings.sample_rate
        )
    if name == "assemblyai":
        return AssemblyAISTTProvider(api_key=settings.assemblyai_key, sample_rate=settings.sample_rate)
    if name == "groq_whisper":
        return GroqWhisperSTTProvider(api_key=settings.groq_key, model=settings.stt_model)
    if name == "mock":
        return MockSTTProvider()
    raise ValueError(f"Unknown STT provider: {name!r}")


def create_llm(settings: Settings) -> BaseLLMProvider:
    name = settings.llm_provider
    if name == "groq":
        return GroqLLMProvider(api_key=settings.groq_key, model=settings.llm_model)
    if name == "openai":
        return OpenAILLMProvider(api_key=settings.openai_key, model=settings.llm_model)
    if name == "anthropic":
        return AnthropicLLMProvider(api_key=settings.anthropic_key, model=settings.llm_model)
    if name == "echo":
        return EchoLLMProvider()
    raise ValueError(f"Unknown LLM provider: {name!r}")


def create_tts(settings: Settings) -> BaseTTSProvider:
    name = settings.tts_provider
    if name == "cartesia":
        return CartesiaTTSProvider(
            api_key=settings.cartesia_key, voice_id=settings.tts_voice, sample_rate=settings.sample_rate
        )
    if name == "deepgram":
        return DeepgramTTSProvider(
            api_key=settings.deepgram_key, voice=settings.tts_voice, sample_rate=settings.sample_rate
        )
    if name == "elevenlabs":
        return ElevenLabsTTSProvider(api_key=settings.elevenlabs_key, voice_id=settings.tts_voice)
    if name == "mock":
        return MockTTSProvider()
    raise ValueError(f"Unknown TTS provider: {name!r}")
