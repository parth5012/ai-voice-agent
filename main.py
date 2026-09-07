"""Entrypoint: serve WS server, run text demo, or inspect providers.

Usage:
  uv run python main.py                      # serve on HOST:PORT
  uv run python main.py --list-providers     # show supported STT/LLM/TTS
  uv run python main.py --check              # show active providers + missing keys
  uv run python main.py --text "hello"       # one text turn (LLM+TTS, prints reply)
  uv run python main.py --repl               # interactive text chat loop
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from voice_agent.config import (  # noqa: E402
    SUPPORTED_LLM,
    SUPPORTED_STT,
    SUPPORTED_TTS,
    check_settings,
    load_settings,
)
from voice_agent.core.pipeline import VoicePipeline  # noqa: E402


def cmd_list() -> None:
    print(f"STT: {', '.join(SUPPORTED_STT)}")
    print(f"LLM: {', '.join(SUPPORTED_LLM)}")
    print(f"TTS: {', '.join(SUPPORTED_TTS)}")
    print("\nSwitch via .env: STT_PROVIDER / LLM_PROVIDER / TTS_PROVIDER")


def cmd_check() -> None:
    s = load_settings()
    print(f"STT={s.stt_provider} (model={s.stt_model})")
    print(f"LLM={s.llm_provider} (model={s.llm_model})")
    print(f"TTS={s.tts_provider} (voice={s.tts_voice})")
    print(f"server=ws://{s.host}:{s.port} sample_rate={s.sample_rate}")
    warnings = check_settings(s)
    if warnings:
        print("\nWarnings:")
        for w in warnings:
            print(f"  ⚠ {w}")
    else:
        print("\nOK: all required keys present.")


async def cmd_text(text: str, save_wav: str = "") -> None:
    from voice_agent.server import run_server  # noqa (keeps import warm)

    _ = run_server
    s = load_settings()
    pipe = VoicePipeline(s)
    print(f"[{pipe.stt.name}/{pipe.llm.name}/{pipe.tts.name}] you: {text}")
    result = await pipe.text_turn(text)
    print(f"assistant: {result.reply_text.strip()}")
    print(f"audio: {len(result.audio_bytes)} bytes PCM16 @ {s.sample_rate}Hz")
    if save_wav and result.audio_bytes:
        import struct
        import wave

        with wave.open(save_wav, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(s.sample_rate)
            w.writeframes(result.audio_bytes)
        print(f"saved {save_wav}")


async def cmd_repl() -> None:
    s = load_settings()
    pipe = VoicePipeline(s)
    print(f"repl [{pipe.stt.name}/{pipe.llm.name}/{pipe.tts.name}] — empty line quits")
    loop = asyncio.get_running_loop()
    while True:
        text = await loop.run_in_executor(None, lambda: input("you: "))
        if not text.strip():
            break
        result = await pipe.text_turn(text)
        print(f"assistant: {result.reply_text.strip()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample multi-provider AI voice agent")
    parser.add_argument("--list-providers", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--text", type=str, default="")
    parser.add_argument("--save-wav", type=str, default="")
    parser.add_argument("--repl", action="store_true")
    args = parser.parse_args()

    if args.list_providers:
        cmd_list()
    elif args.check:
        cmd_check()
    elif args.text:
        asyncio.run(cmd_text(args.text, args.save_wav))
    elif args.repl:
        asyncio.run(cmd_repl())
    else:
        from voice_agent.server import run_server

        asyncio.run(run_server(load_settings()))


if __name__ == "__main__":
    main()
