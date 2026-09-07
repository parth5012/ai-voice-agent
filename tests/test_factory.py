"""Factory + config switching tests (no network, no keys)."""
from voice_agent.config import Settings, check_settings
from voice_agent.providers.factory import create_llm, create_stt, create_tts


def test_factory_mock_defaults():
    s = Settings(stt_provider="mock", llm_provider="echo", tts_provider="mock")
    assert create_stt(s).name == "mock"
    assert create_llm(s).name == "echo"
    assert create_tts(s).name == "mock"


def test_factory_unknown_raises():
    import pytest

    with pytest.raises(ValueError):
        create_stt(Settings(stt_provider="nope", llm_provider="echo", tts_provider="mock"))
    with pytest.raises(ValueError):
        create_llm(Settings(stt_provider="mock", llm_provider="nope", tts_provider="mock"))
    with pytest.raises(ValueError):
        create_tts(Settings(stt_provider="mock", llm_provider="echo", tts_provider="nope"))


def test_factory_requires_keys():
    import pytest

    s = Settings(stt_provider="deepgram", llm_provider="echo", tts_provider="mock")
    s.deepgram_key = ""
    with pytest.raises(ValueError):
        create_stt(s)


def test_check_settings_warns_missing_key():
    s = Settings(stt_provider="deepgram", llm_provider="groq", tts_provider="cartesia")
    s.deepgram_key = ""
    s.groq_key = ""
    s.cartesia_key = ""
    warnings = check_settings(s)
    assert len(warnings) >= 3
