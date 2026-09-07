"""Shared config for the sample voice agent (env-driven provider switching)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from dotenv import load_dotenv

load_dotenv()

SUPPORTED_STT = ("deepgram", "assemblyai", "groq_whisper", "mock")
SUPPORTED_LLM = ("groq", "openai", "anthropic", "echo")
SUPPORTED_TTS = ("cartesia", "deepgram", "elevenlabs", "mock")


@dataclass
class Settings:
    stt_provider: str = field(default_factory=lambda: os.getenv("STT_PROVIDER", "mock"))
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "echo"))
    tts_provider: str = field(default_factory=lambda: os.getenv("TTS_PROVIDER", "mock"))

    deepgram_key: str = field(default_factory=lambda: os.getenv("DEEPGRAM_API_KEY", ""), repr=False)
    cartesia_key: str = field(default_factory=lambda: os.getenv("CARTESIA_API_KEY", ""), repr=False)
    groq_key: str = field(default_factory=lambda: os.getenv("GROQ_API_KEY", ""), repr=False)
    openai_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""), repr=False)
    anthropic_key: str = field(default_factory=lambda: os.getenv("ANTHROPIC_API_KEY", ""), repr=False)
    assemblyai_key: str = field(default_factory=lambda: os.getenv("ASSEMBLYAI_API_KEY", ""), repr=False)
    elevenlabs_key: str = field(default_factory=lambda: os.getenv("ELEVENLABS_API_KEY", ""), repr=False)

    stt_model: str = field(default_factory=lambda: os.getenv("STT_MODEL", ""))
    llm_model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", ""))
    tts_voice: str = field(default_factory=lambda: os.getenv("TTS_VOICE", ""))
    system_prompt: str = field(
        default_factory=lambda: os.getenv(
            "SYSTEM_PROMPT", "You are a helpful voice assistant. Keep replies under 3 sentences."
        )
    )

    sample_rate: int = field(default_factory=lambda: int(os.getenv("SAMPLE_RATE", "16000")))
    channels: int = 1
    host: str = field(default_factory=lambda: os.getenv("HOST", "127.0.0.1"))
    port: int = field(default_factory=lambda: int(os.getenv("PORT", "8000")))

    def __post_init__(self) -> None:
        self.stt_provider = self.stt_provider.strip().lower() or "mock"
        self.llm_provider = self.llm_provider.strip().lower() or "echo"
        self.tts_provider = self.tts_provider.strip().lower() or "mock"
        # sensible per-provider defaults (overridable via *_MODEL / TTS_VOICE)
        if not self.stt_model:
            self.stt_model = {
                "deepgram": "nova-3",
                "assemblyai": "best",
                "groq_whisper": "whisper-large-v3-turbo",
                "mock": "mock",
            }.get(self.stt_provider, "nova-3")
        if not self.llm_model:
            self.llm_model = {
                "groq": "llama-3.3-70b-versatile",
                "openai": "gpt-4o-mini",
                "anthropic": "claude-3-5-haiku-latest",
                "echo": "echo",
            }.get(self.llm_provider, "gpt-4o-mini")
        if not self.tts_voice:
            self.tts_voice = {
                "cartesia": "a0e99841-438c-4a64-b679-ae501e7d6091",
                "deepgram": "aura-asteria-en",
                "elevenlabs": "pNInz6obpgDQGcFmaJgB",
                "mock": "mock",
            }.get(self.tts_provider, "mock")


def load_settings() -> Settings:
    return Settings()


def required_key(provider: str, settings: Settings) -> str:
    """Return the env var name holding the key for a provider ('' if none needed)."""
    mapping = {
        "deepgram": "DEEPGRAM_API_KEY",
        "assemblyai": "ASSEMBLYAI_API_KEY",
        "groq_whisper": "GROQ_API_KEY",
        "groq": "GROQ_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
        "cartesia": "CARTESIA_API_KEY",
        "elevenlabs": "ELEVENLABS_API_KEY",
        "mock": "",
        "echo": "",
    }
    _ = settings
    return mapping.get(provider, "")


def check_settings(settings: Settings) -> list[str]:
    """Return human-readable warnings (missing keys, unknown names)."""
    warnings: list[str] = []
    if settings.stt_provider not in SUPPORTED_STT:
        warnings.append(f"Unknown STT_PROVIDER={settings.stt_provider!r} (supported: {', '.join(SUPPORTED_STT)})")
    if settings.llm_provider not in SUPPORTED_LLM:
        warnings.append(f"Unknown LLM_PROVIDER={settings.llm_provider!r} (supported: {', '.join(SUPPORTED_LLM)})")
    if settings.tts_provider not in SUPPORTED_TTS:
        warnings.append(f"Unknown TTS_PROVIDER={settings.tts_provider!r} (supported: {', '.join(SUPPORTED_TTS)})")
    key_by_provider = {
        "deepgram": settings.deepgram_key,
        "assemblyai": settings.assemblyai_key,
        "groq_whisper": settings.groq_key,
        "groq": settings.groq_key,
        "openai": settings.openai_key,
        "anthropic": settings.anthropic_key,
        "cartesia": settings.cartesia_key,
        "elevenlabs": settings.elevenlabs_key,
    }
    for name in (settings.stt_provider, settings.llm_provider, settings.tts_provider):
        if name in key_by_provider and not key_by_provider[name]:
            warnings.append(f"Missing {required_key(name, settings)} for provider {name!r} — will fail at runtime (use mock/echo for keyless demo).")
    return warnings
