"""WebSocket voice server: browser mic (PCM16) in, transcripts + LLM tokens + TTS audio out.

Protocol (single WS at / or /ws):
  C->S binary : PCM16 mono (default 16kHz) mic chunks
  C->S JSON   : {"type":"text","text":"hello"} (typed fallback, no mic needed)
              | {"type":"interrupt"} (barge-in: cancel current TTS/LLM turn)
              | {"type":"reset"} (clear history)
  S->C JSON   : {"type":"ready",...} | {"type":"transcript_final","text"}
              | {"type":"llm_token","text"} | {"type":"llm_done","text"}
              | {"type":"tts_start"} | {"type":"tts_end"} | {"type":"clear_audio"}
              | {"type":"error","message"}
  S->C binary : PCM16 TTS audio chunks
"""
from __future__ import annotations

import asyncio
import json

import websockets
from websockets.asyncio.server import serve

from .config import Settings, check_settings
from .core.audio import is_speech
from .core.pipeline import VoicePipeline


async def handle_client(ws, settings: Settings) -> None:
    pipeline = VoicePipeline(settings)
    await ws.send(json.dumps({"type": "ready", **pipeline.describe()}))
    for w in check_settings(settings):
        await ws.send(json.dumps({"type": "warning", "message": w}))

    current_cancel: asyncio.Event | None = None
    use_streaming_stt = pipeline.stt.name in ("deepgram", "assemblyai")
    stt_task: asyncio.Task | None = None

    if use_streaming_stt:
        try:
            await pipeline.stt.connect()
        except Exception as e:
            await ws.send(json.dumps({"type": "error", "message": f"STT connect failed: {e}"}))
            use_streaming_stt = False

    async def stt_forwarder() -> None:
        assert use_streaming_stt
        async for tr in pipeline.stt.recv_transcript():  # type: ignore[union-attr]
            if tr.text == "__UTTERANCE_END__" or not tr.text:
                continue
            if tr.is_final:
                await ws.send(json.dumps({"type": "transcript_final", "text": tr.text}))
                await run_text_turn(tr.text)
            else:
                await ws.send(json.dumps({"type": "transcript_interim", "text": tr.text}))

    async def run_text_turn(text: str) -> None:
        nonlocal current_cancel
        if current_cancel is not None:
            current_cancel.set()  # barge-in: cancel previous turn
            await ws.send(json.dumps({"type": "clear_audio"}))
        current_cancel = asyncio.Event()
        cancel = current_cancel
        await ws.send(json.dumps({"type": "tts_start"}))
        loop = asyncio.get_running_loop()

        def _on_token(tok: str) -> None:
            loop.call_soon_threadsafe(
                lambda: asyncio.ensure_future(ws.send(json.dumps({"type": "llm_token", "text": tok})))
            )

        def _on_audio(chunk: bytes) -> None:
            loop.call_soon_threadsafe(lambda: asyncio.ensure_future(ws.send(chunk)))

        try:
            result = await pipeline.text_turn(text, cancel=cancel, on_token=_on_token, on_audio=_on_audio)
            await ws.send(json.dumps({"type": "llm_done", "text": result.reply_text}))
        except Exception as e:
            await ws.send(json.dumps({"type": "error", "message": str(e)}))
        finally:
            if not cancel.is_set():
                await ws.send(json.dumps({"type": "tts_end"}))

    if use_streaming_stt:
        stt_task = asyncio.create_task(stt_forwarder())

    # Naive turn detection for non-streaming STT: accumulate speech, cut on 600ms silence.
    pcm_buffer = bytearray()
    silence_chunks = 0
    try:
        async for msg in ws:
            if isinstance(msg, bytes):
                # Barge-in: incoming speech while TTS active cancels it.
                if current_cancel is not None and not current_cancel.is_set() and is_speech(msg):
                    current_cancel.set()
                    await ws.send(json.dumps({"type": "clear_audio"}))
                if use_streaming_stt:
                    try:
                        await pipeline.stt.send_audio(msg)  # type: ignore[union-attr]
                    except Exception as e:
                        await ws.send(json.dumps({"type": "error", "message": f"STT send failed: {e}"}))
                else:
                    if is_speech(msg):
                        pcm_buffer += msg
                        silence_chunks = 0
                    else:
                        silence_chunks += 1
                        if pcm_buffer:
                            pcm_buffer += msg
                        if pcm_buffer and silence_chunks >= 30:  # ~600ms @20ms frames
                            audio = bytes(pcm_buffer)
                            pcm_buffer.clear()
                            silence_chunks = 0
                            stt_res = await pipeline.stt.transcribe(audio, settings.sample_rate)
                            if stt_res.text and stt_res.text != "__UTTERANCE_END__":
                                await ws.send(
                                    json.dumps({"type": "transcript_final", "text": stt_res.text})
                                )
                                await run_text_turn(stt_res.text)
            else:
                try:
                    data = json.loads(msg)
                except json.JSONDecodeError:
                    continue
                mtype = data.get("type")
                if mtype == "text" and str(data.get("text", "")).strip():
                    text = str(data["text"]).strip()
                    await ws.send(json.dumps({"type": "transcript_final", "text": text}))
                    await run_text_turn(text)
                elif mtype == "interrupt":
                    if current_cancel is not None:
                        current_cancel.set()
                    await ws.send(json.dumps({"type": "clear_audio"}))
                elif mtype == "reset":
                    pipeline.history = pipeline.history[:1]
                    await ws.send(json.dumps({"type": "ready", **pipeline.describe()}))
    finally:
        if stt_task:
            stt_task.cancel()
        try:
            await pipeline.stt.close()
        except Exception:
            pass
        try:
            await pipeline.tts.close()
        except Exception:
            pass


async def run_server(settings: Settings) -> None:
    async def _handler(ws) -> None:
        await handle_client(ws, settings)

    print(f"Voice agent WS server on ws://{settings.host}:{settings.port}  (STT={settings.stt_provider} LLM={settings.llm_provider} TTS={settings.tts_provider})")
    async with await serve(_handler, settings.host, settings.port):
        await asyncio.get_running_loop().create_future()  # run forever
