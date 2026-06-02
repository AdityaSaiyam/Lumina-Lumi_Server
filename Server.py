# SERVER FOR STELLA RUNNING ON T4 GPUs KAGGLE ENV

import asyncio
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any

import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from kaggle_secrets import UserSecretsClient
from pyngrok import ngrok

from BRAIN.brain import (
    RTE,
    RTE_EXECUTOR,
    RTE_MODEL_KEY,
    StabQueue,
    build_chat_messages,
    load_groq_client,
    load_rte_model,
    run_parallel_rte,
    split_intents,
    stream_llm_response,
)
from STT.stt import STT_MODEL_KEY, load_stt_model, pcm_to_float, transcribe_sync
from TTS.tts import (
    DEFAULT_SPEED,
    ENGLISH_TTS_VOICE,
    HINDI_TTS_VOICE,
    StreamingTextSplitter,
    TTS_PIPELINES_KEY,
    float_to_pcm,
    load_tts_models,
    make_tts_binary_frame,
    split_tts_language_chunks,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pipeline")

HOST = "0.0.0.0"
PORT = 8000
PARTIAL_EVERY = 8_000

LEADING_WAKE_WORD_PATTERN = re.compile(
    r"^\s*(?:hey\s+lumi|lumi)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)

models: dict[str, Any] = {}

STT_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stt")
TTS_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")


def normalize_input_mode(payload: dict[str, Any] | None) -> str:
    if not isinstance(payload, dict):
        return "auto"

    value = payload.get("input_mode")
    if value is None and isinstance(payload.get("metadata"), dict):
        value = payload["metadata"].get("input_mode")

    normalized = str(value or "").strip().lower()
    if normalized == "push_button":
        return "push_button"
    if normalized == "wake_word":
        return "wake_word"
    return "auto"


def strip_leading_wake_word(text: str) -> str:
    return LEADING_WAKE_WORD_PATTERN.sub("", text or "", count=1).strip()


class PipelineSession:
    """
    One instance per connected client.
    Coordinates turn lifecycle, active-turn audio buffering, STT, LLM, TTS, and RTE.
    """

    def __init__(self, ws: WebSocket, loop: asyncio.AbstractEventLoop):
        self.ws = ws
        self.loop = loop
        self._send_lock = asyncio.Lock()
        self._chat_history: list[dict[str, str]] = []

        self._audio_buf = bytearray()
        self._sentence_buf = bytearray()
        self._partial_counter = 0
        self._partial_task: asyncio.Task | None = None

        self._sentence_id = 0
        self._stab_queue: StabQueue | None = None
        self._last_text = ""

        self._turn_seq = 0
        self._turn_started = False
        self._turn_input_mode = "auto"
        self._client_turn_id: Any = None
        self._activation_mode: str | None = None

    def update_chat_history(self, chat_history):
        cleaned = []
        if not isinstance(chat_history, list):
            self._chat_history = cleaned
            return

        for item in chat_history:
            if not isinstance(item, dict):
                continue
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
            if role not in {"system", "user", "assistant"} or not content:
                continue
            cleaned.append({"role": role, "content": content})

        self._chat_history = cleaned[-12:]

    def _reset_audio_buffers(self):
        self._audio_buf.clear()
        self._sentence_buf.clear()
        self._partial_counter = 0
        self._partial_task = None

    def _begin_turn(self, input_mode: str, client_turn_id: Any = None):
        self._turn_seq += 1
        self._turn_started = True
        self._turn_input_mode = input_mode
        self._client_turn_id = client_turn_id
        self._activation_mode = input_mode if input_mode in {"push_button", "wake_word"} else None
        self._last_text = ""

        if self._stab_queue:
            self._stab_queue.cancel_all()
            self._stab_queue = None

        log.info("Turn started seq=%d client_turn_id=%s input_mode=%s", self._turn_seq, client_turn_id, input_mode)

    def _close_turn(self) -> tuple[int, Any, str, str | None]:
        turn_seq = self._turn_seq
        client_turn_id = self._client_turn_id
        input_mode = self._turn_input_mode
        activation_mode = self._activation_mode

        self._turn_started = False
        self._turn_input_mode = "auto"
        self._client_turn_id = None
        self._activation_mode = None
        self._last_text = ""

        return turn_seq, client_turn_id, input_mode, activation_mode

    def _update_auto_activation(self, text: str) -> tuple[bool, str | None]:
        _ = text
        if self._turn_input_mode in {"push_button", "wake_word"}:
            return True, self._turn_input_mode
        return False, None

    @staticmethod
    def _prepare_llm_text(text: str, input_mode: str) -> str:
        if input_mode == "push_button":
            return text.strip()
        clean = text.strip()
        stripped = strip_leading_wake_word(clean)
        return stripped if stripped != clean else clean

    async def _send_json(self, frame: dict):
        try:
            async with self._send_lock:
                await self.ws.send_json(frame)
        except Exception as e:
            log.debug("send_json error: %s", e)

    async def _send_bytes(self, data: bytes):
        try:
            async with self._send_lock:
                await self.ws.send_bytes(data)
        except Exception as e:
            log.debug("send_bytes error: %s", e)

    def _send_json_ts(self, frame: dict):
        asyncio.run_coroutine_threadsafe(self._send_json(frame), self.loop)

    def _send_bytes_ts(self, data: bytes):
        asyncio.run_coroutine_threadsafe(self._send_bytes(data), self.loop)

    async def _on_rte_execute(self, tool_call: dict, window_ms: int, lat: float):
        await self._send_json({
            "type": "tool_call",
            "tool": tool_call["tool"],
            "args": tool_call["args"],
            "confidence": tool_call["confidence"],
            "segment": tool_call["segment"],
            "window_ms": window_ms,
            "rte_lat_ms": round(lat, 4),
        })

    def _dispatch_rte(self, text: str):
        rte_model = models.get(RTE_MODEL_KEY)
        if not RTE or rte_model is None:
            return

        text = text.strip()
        if not text:
            return

        is_new = not text.lower().startswith(self._last_text.lower()[:20]) if self._last_text else True
        if is_new or self._stab_queue is None:
            if self._stab_queue:
                self._stab_queue.cancel_all()
            self._stab_queue = StabQueue(self._on_rte_execute, self.loop)
        self._last_text = text
        sq = self._stab_queue

        def _run():
            import time

            t0 = time.perf_counter()
            segments = split_intents(text)
            results = run_parallel_rte(rte_model, segments)
            for r in results:
                sq.upsert(r)
            wall_ms = (time.perf_counter() - t0) * 1000
            self._send_json_ts({
                "type": "rte_tick",
                "text": text,
                "wall_ms": round(wall_ms, 3),
                "segments": [
                    {
                        "idx": r["segment_idx"],
                        "text": r["segment"],
                        "label": r["label"],
                        "conf": round(r["conf"], 4),
                        "mode": r["mode"],
                        "lat_ms": round(r["lat"], 4),
                        "top3": r["top3"],
                        "tool_call": r["tool_call"],
                        "queue_state": sq.slot_state(r["segment_idx"]),
                        "window_ms": sq.slot_window(r["segment_idx"]),
                        "time_remaining_ms": round(sq.time_remaining(r["segment_idx"]), 3)
                        if sq.time_remaining(r["segment_idx"]) is not None
                        else None,
                        "streak": sq.trackers[r["segment_idx"]].streak
                        if r["segment_idx"] in sq.trackers
                        else 0,
                    }
                    for r in results
                ],
                "queue_log": sq.log[-6:],
            })

        RTE_EXECUTOR.submit(_run)

    async def _run_partial_stt(self, turn_seq: int, client_turn_id: Any, input_mode: str, raw: bytes):
        if len(raw) < 4000:
            return

        stt_model = models.get(STT_MODEL_KEY)
        if stt_model is None:
            raise RuntimeError("STT model is not loaded")

        def _infer():
            return transcribe_sync(stt_model, pcm_to_float(raw), beam_size=1)

        text = await self.loop.run_in_executor(STT_EXECUTOR, _infer)
        if not text:
            return

        if not self._turn_started or turn_seq != self._turn_seq or input_mode != self._turn_input_mode:
            log.debug("Dropping stale partial STT turn_seq=%d input_mode=%s", turn_seq, input_mode)
            return

        intentional, activation_mode = self._update_auto_activation(text)
        llm_text = self._prepare_llm_text(text, input_mode) if intentional else ""
        log.info("Partial STT chars=%d audio_bytes=%d", len(text), len(raw))
        await self._send_json({
            "type": "stt_partial",
            "turn_id": turn_seq,
            "client_turn_id": client_turn_id,
            "text": text,
            "is_final": False,
            "input_mode": input_mode,
            "intentional": intentional,
            "activation_mode": activation_mode,
            "audio_bytes": len(raw),
        })
        if intentional and llm_text:
            self._dispatch_rte(llm_text)

    def _schedule_partial_stt(self) -> None:
        if self._partial_task and not self._partial_task.done():
            return

        raw = bytes(self._audio_buf)
        if len(raw) < 4000:
            return

        turn_seq = self._turn_seq
        client_turn_id = self._client_turn_id
        input_mode = self._turn_input_mode

        async def _runner():
            try:
                await self._run_partial_stt(turn_seq, client_turn_id, input_mode, raw)
            finally:
                self._partial_task = None

        self._partial_task = asyncio.create_task(_runner())

    def _synthesise_and_send(
        self,
        turn_seq: int,
        client_turn_id: Any,
        sentence_id: int,
        segment_id: int,
        is_last_segment: bool,
        text: str,
    ):
        try:
            self._send_json_ts({
                "type": "tts_segment_start",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "segment_id": segment_id,
                "segment_order": segment_id,
                "is_last": is_last_segment,
                "text": text,
            })
            chunks = split_tts_language_chunks(text)
            pipelines = models.get(TTS_PIPELINES_KEY, {})
            emitted_audio = False

            for chunk in chunks:
                pipeline = pipelines.get(chunk.lang_code)
                if pipeline is None:
                    raise RuntimeError(f"TTS pipeline unavailable for lang={chunk.lang_code}")

                log.debug(
                    "Synthesising TTS sentence=%d seg=%d lang=%s voice=%s chars=%d",
                    sentence_id,
                    segment_id,
                    chunk.lang_code,
                    chunk.voice,
                    len(chunk.text),
                )
                generator = pipeline(chunk.text, voice=chunk.voice, speed=DEFAULT_SPEED)
                for _, _, audio in generator:
                    pcm = float_to_pcm(audio)
                    if not pcm:
                        continue
                    emitted_audio = True
                    frame = make_tts_binary_frame(sentence_id, segment_id, False, pcm)
                    self._send_bytes_ts(frame)

            end_frame = make_tts_binary_frame(sentence_id, segment_id, is_last_segment, b"")
            self._send_bytes_ts(end_frame)
            self._send_json_ts({
                "type": "tts_segment_end",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "segment_id": segment_id,
                "segment_order": segment_id,
                "is_last": is_last_segment,
                "text": text,
                "had_audio": emitted_audio,
                "tts_chunks": [
                    {"lang": chunk.lang_code, "voice": chunk.voice, "text": chunk.text}
                    for chunk in chunks
                ],
            })
        except Exception as e:
            log.exception("TTS error sentence=%d seg=%d: %s", sentence_id, segment_id, e)
            self._send_json_ts({
                "type": "tts_error",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "segment_id": segment_id,
                "message": str(e),
            })

    async def _run_llm_tts(self, transcript: str, turn_seq: int, client_turn_id: Any, sentence_id: int):
        splitter = StreamingTextSplitter(min_words=2, max_words=20)
        segment_id = 0
        tts_futures = []
        tts_started = False

        try:
            log.info("LLM start sentence=%d transcript_chars=%d history=%d", sentence_id, len(transcript), len(self._chat_history))
            messages = build_chat_messages(self._chat_history, transcript)
            await self._send_json({
                "type": "llm_started",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "transcript": transcript,
            })
            stream = stream_llm_response(models, messages)

            emitted_any_token = False
            emitted_text: list[str] = []
            for chunk in stream:
                delta = chunk.choices[0].delta.content if chunk.choices else None
                if not delta:
                    continue
                if not emitted_any_token:
                    emitted_any_token = True
                    await self._send_json({
                        "type": "llm_first_token",
                        "turn_id": turn_seq,
                        "client_turn_id": client_turn_id,
                        "sentence_id": sentence_id,
                    })
                emitted_text.append(delta)
                await self._send_json({
                    "type": "llm_token",
                    "turn_id": turn_seq,
                    "client_turn_id": client_turn_id,
                    "token": delta,
                    "sentence_id": sentence_id,
                })

                for seg_text, _is_complete in splitter.append(delta, final=False):
                    segment_id, tts_started = await self._dispatch_tts_segment(
                        turn_seq, client_turn_id, sentence_id, segment_id, False, seg_text, tts_started, tts_futures
                    )

            flushed_segments = splitter.append("", final=True)
            for flush_index, (seg_text, _is_complete) in enumerate(flushed_segments):
                is_last = flush_index == len(flushed_segments) - 1
                segment_id, tts_started = await self._dispatch_tts_segment(
                    turn_seq, client_turn_id, sentence_id, segment_id, is_last, seg_text, tts_started, tts_futures
                )

            if not emitted_any_token:
                log.warning("LLM returned no stream tokens for sentence=%d", sentence_id)

            await self._send_json({
                "type": "llm_finished",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "response_text": "".join(emitted_text).strip(),
                "total_segments": segment_id,
            })

            if tts_futures:
                await asyncio.gather(*tts_futures, return_exceptions=True)
                log.info("Sentence %d TTS complete segments=%d", sentence_id, segment_id)
            else:
                log.warning("No TTS segments emitted for sentence=%d", sentence_id)

            await self._send_json({
                "type": "tts_finished",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "total_segments": segment_id,
            })
        except Exception as e:
            log.exception("LLM/TTS error sentence=%d: %s", sentence_id, e)
            await self._send_json({
                "type": "error",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "message": str(e),
            })

    async def _dispatch_tts_segment(
        self,
        turn_seq: int,
        client_turn_id: Any,
        sentence_id: int,
        segment_id: int,
        is_last: bool,
        seg_text: str,
        tts_started: bool,
        tts_futures: list,
    ) -> tuple[int, bool]:
        seg_id = segment_id
        if not tts_started:
            tts_started = True
            await self._send_json({
                "type": "tts_started",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "first_segment_id": seg_id,
            })
        log.info("Dispatching TTS sentence=%d segment=%d chars=%d final=%s", sentence_id, seg_id, len(seg_text), is_last)
        fut = self.loop.run_in_executor(
            TTS_EXECUTOR,
            self._synthesise_and_send,
            turn_seq,
            client_turn_id,
            sentence_id,
            seg_id,
            is_last,
            seg_text,
        )
        tts_futures.append(fut)
        return segment_id + 1, tts_started

    async def on_audio(self, pcm_data: bytes):
        if not self._turn_started:
            log.debug("Ignoring audio frame because no client turn is active")
            return

        self._sentence_buf.extend(pcm_data)
        self._audio_buf.extend(pcm_data)

        self._partial_counter += len(pcm_data)
        if self._partial_counter >= PARTIAL_EVERY:
            self._partial_counter = 0
            self._schedule_partial_stt()

    async def _finalize_turn(self, source: str):
        raw = bytes(self._sentence_buf)
        turn_seq, client_turn_id, input_mode, activation_mode = self._close_turn()
        self._reset_audio_buffers()

        if len(raw) < 8000:
            log.info("Skipping %s finalization because audio too short bytes=%d turn_seq=%d mode=%s", source, len(raw), turn_seq, input_mode)
            await self._send_json({
                "type": "turn_ignored",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "input_mode": input_mode,
                "message": "Audio was too short to transcribe.",
            })
            return

        sentence_id = self._sentence_id
        self._sentence_id += 1

        stt_model = models.get(STT_MODEL_KEY)
        if stt_model is None:
            raise RuntimeError("STT model is not loaded")

        def _final_stt():
            return transcribe_sync(stt_model, pcm_to_float(raw), beam_size=5)

        log.info("Final STT start source=%s sentence=%d audio_bytes=%d", source, sentence_id, len(raw))
        await self._send_json({
            "type": "stt_final_started",
            "turn_id": turn_seq,
            "client_turn_id": client_turn_id,
            "sentence_id": sentence_id,
            "source": source,
            "audio_bytes": len(raw),
        })
        text = await self.loop.run_in_executor(STT_EXECUTOR, _final_stt)
        if not text:
            log.warning("Final STT returned empty transcript source=%s sentence=%d", source, sentence_id)
            await self._send_json({
                "type": "turn_ignored",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "input_mode": input_mode,
                "message": "Final STT returned empty text.",
            })
            return

        intentional = input_mode in {"push_button", "wake_word"}
        llm_text = self._prepare_llm_text(text, input_mode) if intentional else ""

        log.info("Final STT complete source=%s sentence=%d chars=%d text=%s", source, sentence_id, len(text), text)
        await self._send_json({
            "type": "stt_final",
            "turn_id": turn_seq,
            "client_turn_id": client_turn_id,
            "text": text,
            "is_final": True,
            "sentence_id": sentence_id,
            "input_mode": input_mode,
            "intentional": intentional,
            "activation_mode": activation_mode,
            "llm_text": llm_text,
        })

        if not intentional:
            log.info("Ignoring non-client-activated turn sentence=%d input_mode=%s", sentence_id, input_mode)
            await self._send_json({
                "type": "turn_ignored",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "input_mode": input_mode,
                "message": "Ignored speech because no client wake activation was received.",
            })
            return

        if not llm_text:
            log.info("Ignoring sentence=%d because only the wake word was detected", sentence_id)
            await self._send_json({
                "type": "turn_ignored",
                "turn_id": turn_seq,
                "client_turn_id": client_turn_id,
                "sentence_id": sentence_id,
                "input_mode": input_mode,
                "message": "Wake word detected, but no request followed it.",
            })
            return

        self._dispatch_rte(llm_text)
        asyncio.create_task(self._run_llm_tts(llm_text, turn_seq, client_turn_id, sentence_id))

    def cleanup(self):
        if self._stab_queue:
            self._stab_queue.cancel_all()

    async def on_start_of_turn(self, payload: dict[str, Any]) -> None:
        input_mode = normalize_input_mode(payload)
        client_turn_id = payload.get("turn_id")
        if self._sentence_buf:
            log.info("Resetting buffered audio bytes=%d due to new start_of_turn input_mode=%s", len(self._sentence_buf), input_mode)
        self._reset_audio_buffers()
        self._begin_turn(input_mode, client_turn_id=client_turn_id)
        await self._send_json({
            "type": "turn_started",
            "turn_id": self._turn_seq,
            "client_turn_id": self._client_turn_id,
            "input_mode": self._turn_input_mode,
        })

    async def on_end_of_turn(self, payload: dict[str, Any]) -> None:
        input_mode = normalize_input_mode(payload)
        client_turn_id = payload.get("turn_id")
        if not self._turn_started:
            self._begin_turn(input_mode, client_turn_id=client_turn_id)
        else:
            self._turn_input_mode = input_mode
            if client_turn_id is not None:
                self._client_turn_id = client_turn_id
            if input_mode in {"push_button", "wake_word"}:
                self._activation_mode = input_mode

        reason = str(payload.get("reason", "client")).strip() or "client"
        log.info(
            "Received end_of_turn turn=%s reason=%s mode=%s bytes_sent=%s speech_detected=%s buffered_sentence_bytes=%d",
            client_turn_id,
            reason,
            input_mode,
            payload.get("bytes_sent"),
            payload.get("speech_detected"),
            len(self._sentence_buf),
        )
        await self._send_json({
            "type": "speech_end_received",
            "turn_id": self._turn_seq,
            "client_turn_id": self._client_turn_id,
            "input_mode": self._turn_input_mode,
            "reason": reason,
            "speech_detected": payload.get("speech_detected"),
            "silence_frames": payload.get("silence_frames"),
            "silence_duration_ms": payload.get("silence_duration_ms"),
            "buffered_audio_bytes": len(self._sentence_buf),
        })
        if not self._sentence_buf:
            log.info("Ignoring end_of_turn because no buffered audio is present")
            if self._turn_started:
                self._close_turn()
                self._reset_audio_buffers()
            return
        await self._finalize_turn(f"client:{reason}")


@asynccontextmanager
async def lifespan(_: FastAPI):
    log.info("Loading Whisper large-v3-turbo on CUDA...")
    load_stt_model(models)
    log.info("Whisper ready ✓")

    log.info("Loading Kokoro TTS...")
    load_tts_models(models)
    log.info("Kokoro ready ✓ voices preloaded english=%s hindi=%s", ENGLISH_TTS_VOICE, HINDI_TTS_VOICE)

    load_groq_client(models)
    log.info("Groq client ready ✓")

    load_rte_model(models)

    try:
        secrets = UserSecretsClient()
        ngrok_key = secrets.get_secret("NGROK_TOKEN")
        ngrok.set_auth_token(ngrok_key)
        tunnel = ngrok.connect(PORT)
        ws_url = tunnel.public_url.replace("http", "ws") + "/ws"
        print(f"\n{'=' * 60}")
        print(f"  WebSocket: {ws_url}")
        print("")
        print("  <- send    raw PCM s16le 16 kHz mono (bytes)")
        print("  -> receive {type:'turn_started'} / {type:'speech_end_received'}")
        print("  -> receive {type:'stt_partial'} / {type:'stt_final'}")
        print("  -> receive {type:'llm_started'} / {type:'llm_token'} / {type:'llm_finished'}")
        print("  -> receive {type:'tts_started'} / {type:'tts_segment_start'} / {type:'tts_segment_end'} / {type:'tts_finished'}")
        print("  -> receive {type:'rte_tick'} / {type:'tool_call'}")
        print("  -> receive binary frames           TTS PCM (6-byte header)")
        print(f"{'=' * 60}\n")
    except Exception as e:
        log.warning("ngrok error: %s", e)

    yield

    log.info("Shutting down...")


app = FastAPI(lifespan=lifespan)


@app.get("/ping")
async def ping():
    return {"status": "ok"}


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_event_loop()
    session = PipelineSession(websocket, loop)
    log.info("Client connected")

    try:
        while True:
            msg = await websocket.receive()
            if "bytes" in msg and msg["bytes"]:
                await session.on_audio(msg["bytes"])
            elif "text" in msg and msg["text"]:
                try:
                    ctrl = json.loads(msg["text"])
                    if isinstance(ctrl, dict):
                        history = ctrl.get("chathistory", ctrl.get("chat_history"))
                        if history is not None:
                            session.update_chat_history(history)
                            log.debug("Updated chat history entries=%d", len(session._chat_history))
                        elif ctrl.get("type") == "start_of_turn":
                            await session.on_start_of_turn(ctrl)
                        elif ctrl.get("type") == "end_of_turn":
                            await session.on_end_of_turn(ctrl)
                        else:
                            log.debug("Control: %s", ctrl)
                except Exception:
                    pass
    except WebSocketDisconnect:
        log.info("Client disconnected")
    except Exception as e:
        log.exception("WS error: %s", e)
    finally:
        session.cleanup()


async def serve_async() -> None:
    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


def main() -> asyncio.Task[None] | None:
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(serve_async())
        return None

    log.info("Detected running event loop; starting server as background task")
    return loop.create_task(serve_async())


if __name__ == "__main__":
    main()
