# Voice Agent — sample multi-provider AI voice app

Turn-based voice pipeline (**STT → LLM → TTS**) over a single WebSocket, with
pluggable providers you switch via `.env` — no code changes.

| Layer | Providers (`<LAYER>_PROVIDER`) | Default |
|---|---|---|
| STT | `deepgram` (Nova-3 streaming) · `assemblyai` (streaming) · `groq_whisper` (REST) · `mock` (keyless) | `mock` |
| LLM | `groq` (Llama-3.3, fastest TTFT) · `openai` (gpt-4o-mini) · `anthropic` (haiku) · `echo` (keyless) | `echo` |
| TTS | `cartesia` (Sonic WS) · `deepgram` (Aura) · `elevenlabs` (Turbo) · `mock` (keyless beep) | `mock` |

## Quickstart (Windows, Python 3.13, uv)

```powershell
uv sync --extra test
Copy-Item .env.example .env   # then edit keys/providers

uv run python main.py --list-providers
uv run python main.py --check
uv run python main.py --text "hello there"        # keyless demo (mock/echo/mock)

# Full server + browser demo:
uv run python main.py                             # ws://127.0.0.1:8000
# open client/index.html in a browser, allow mic, hold-to-talk —
# or just type text (works with mock providers, no mic needed)
```

To use real keys (already in your `.env` for Deepgram + Cartesia):

```ini
STT_PROVIDER=deepgram
LLM_PROVIDER=groq        # needs GROQ_API_KEY
TTS_PROVIDER=cartesia
```

```powershell
uv run python main.py --check   # verifies keys
uv run pytest -q                # 10 tests, keyless
```

## How it works

```
browser mic (PCM16 16kHz) ──WS binary──▶ server.py ──▶ STT provider ──▶ transcript
                                                                              │
history + system prompt ──▶ LLM provider (streaming tokens) ──sentence chunk──▶ TTS provider ──WS binary──▶ browser playback
```

- `src/voice_agent/config.py` — env-driven `Settings`, supported lists, key warnings.
- `src/voice_agent/providers/base.py` — `BaseSTT/LLM/TTSProvider` interfaces.
- `src/voice_agent/providers/factory.py` — `create_stt/llm/tts(settings)` switch.
- `src/voice_agent/providers/stt|llm|tts/` — one file per vendor, raw WS/HTTP (no heavy SDKs, Py3.13-safe).
- `src/voice_agent/core/pipeline.py` — `VoicePipeline.text_turn/audio_turn`, history, barge-in via `asyncio.Event`.
- `src/voice_agent/core/audio.py` — energy VAD fallback, sentence splitter, token→sentence stream.
- `src/voice_agent/server.py` — single-WS server: JSON control + binary PCM in/out, `clear_audio` on interrupt.
- `client/index.html` — mic capture (AudioWorklet-ish ScriptProcessor), playback queue, typed fallback, interrupt button.
- `main.py` — `serve` (default) · `--check` · `--list-providers` · `--text` · `--repl`.

### WS protocol

- C→S binary: PCM16 mono 16k chunks · C→S JSON: `{"type":"text","text"}` / `{"type":"interrupt"}` / `{"type":"reset"}`
- S→C JSON: `ready` · `transcript_interim/final` · `llm_token` · `llm_done` · `tts_start/end` · `clear_audio` · `warning` / `error`
- S→C binary: PCM16 TTS audio

## Adding a provider

1. Subclass the base (`BaseSTTProvider` etc.) in `providers/<layer>/myvendor.py`.
2. Register it in `providers/factory.py` + `config.py` supported tuple.
3. Set `<LAYER>_PROVIDER=myvendor` in `.env`. Done — pipeline/server need no changes.

## Notes / limits (sample-grade)

- Turn-based with naive energy turn-detection for REST STT; streaming STT (Deepgram/AssemblyAI) forwards live + interim transcripts.
- Barge-in cancels LLM/TTS via `asyncio.Event` and emits `clear_audio`; in-flight vendor streams are dropped client-side.
- `mock` STT decodes UTF-8 text payloads (lets you demo without a mic); `mock` TTS emits beeps; `echo` LLM mirrors input.
- Verified: `pytest` green, live WS E2E (`text` → `transcript_final` → `llm_done` → PCM audio) on `mock/echo/mock`.
