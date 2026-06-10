# SERVER FOR STELLA RUNNING ON T4 GPUs KAGGLE ENV

import asyncio
import json
import logging
import re
import contextlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4
from fastapi.responses import JSONResponse
import uvicorn
from fastapi.middleware.cors import CORSMiddleware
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
from BRAIN.TOOLS_ENGINE import TOOLS_ENGINE_KEY, ToolsEngine, load_tools_engine
from BRAIN.tools_router import ToolRouter, tool_result_content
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
    pause_pcm,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("pipeline")

HOST = "0.0.0.0"
PORT = 8000
PARTIAL_EVERY = 8_000
MAX_TOOL_ROUNDS = 3

LEADING_WAKE_WORD_PATTERN = re.compile(
    r"^\s*(?:hey\s+lumi|lumi)\b[\s,.:;!?-]*",
    re.IGNORECASE,
)

models: dict[str, Any] = {}

STT_EXECUTOR = ThreadPoolExecutor(max_workers=2, thread_name_prefix="stt")
TTS_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="tts")

PUBLIC_ERROR_MESSAGES = {
    "BAD_REQUEST": "The request was not valid.",
    "TURN_NOT_ACTIVE": "No active turn is currently open.",
    "AUDIO_TOO_SHORT": "Audio was too short to transcribe.",
    "EMPTY_TRANSCRIPT": "I could not detect speech in that audio.",
    "WAKE_NOT_CONFIRMED": "Speech was ignored because no wake activation was received.",
    "WAKE_ONLY": "Wake word detected, but no request followed it.",
    "STT_UNAVAILABLE": "Speech recognition is not available right now.",
    "STT_FAILED": "Speech recognition failed. Please try again.",
    "LLM_FAILED": "Assistant response generation failed. Please try again.",
    "TTS_FAILED": "Voice synthesis failed. Please try again.",
    "RTE_FAILED": "Realtime intent detection failed.",
    "INTERNAL_ERROR": "Something went wrong. Please try again.",
}


def public_error_message(code: str) -> str:
    return PUBLIC_ERROR_MESSAGES.get(code, PUBLIC_ERROR_MESSAGES["INTERNAL_ERROR"])


def error_frame(
    *,
    code: str,
    message: str | None = None,
    request_id: str | None = None,
    event_type: str = "error",
    retryable: bool = True,
    **context: Any,
) -> dict[str, Any]:
    frame = {
        "type": event_type,
        "code": code,
        "message": message or public_error_message(code),
        "retryable": retryable,
    }
    if request_id:
        frame["request_id"] = request_id
    frame.update({k: v for k, v in context.items() if v is not None})
    return frame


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


def get_field(value: Any, name: str, default: Any = None) -> Any:
    if isinstance(value, dict):
        return value.get(name, default)
    return getattr(value, name, default)


class PipelineSession:
    """
    One instance per connected client.
    Coordinates turn lifecycle, active-turn audio buffering, STT, LLM, TTS, and RTE.
    """

    def __init__(self, ws: WebSocket, loop: asyncio.AbstractEventLoop):
        self.ws = ws
        self.loop = loop
        self.session_id = uuid4().hex[:12]
        self._send_lock = asyncio.Lock()
        self._chat_history: list[dict[str, str]] = []
        self._background_tasks: set[asyncio.Task] = set()
        self._tools_router = ToolRouter(self._send_json)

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
        self._warned_audio_without_turn = False

    def on_tool_result(self, payload: dict[str, Any]) -> bool:
        return self._tools_router.accept_client_tool_result(payload)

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
        if self._partial_task and not self._partial_task.done():
            self._partial_task.cancel()
        self._partial_task = None

    def _begin_turn(self, input_mode: str, client_turn_id: Any = None):
        self._turn_seq += 1
        self._turn_started = True
        self._warned_audio_without_turn = False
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

    async def _send_error(
        self,
        *,
        code: str,
        request_id: str | None = None,
        event_type: str = "error",
        retryable: bool = True,
        exc: BaseException | None = None,
        log_message: str | None = None,
        **context: Any,
    ) -> None:
        public = error_frame(
            code=code,
            request_id=request_id,
            event_type=event_type,
            retryable=retryable,
            session_id=self.session_id,
            **context,
        )
        log_context = " ".join(f"{k}={v}" for k, v in public.items() if k not in {"message", "type"})
        if exc is not None:
            log.error(
                "%s %s",
                log_message or public["message"],
                log_context,
                exc_info=(type(exc), exc, exc.__traceback__),
            )
        else:
            log.warning("%s %s", log_message or public["message"], log_context)
        await self._send_json(public)

    def _send_error_ts(
        self,
        *,
        code: str,
        request_id: str | None = None,
        event_type: str = "error",
        retryable: bool = True,
        exc: BaseException | None = None,
        log_message: str | None = None,
        **context: Any,
    ) -> None:
        asyncio.run_coroutine_threadsafe(
            self._send_error(
                code=code,
                request_id=request_id,
                event_type=event_type,
                retryable=retryable,
                exc=exc,
                log_message=log_message,
                **context,
            ),
            self.loop,
        )

    def _track_background_task(self, task: asyncio.Task) -> None:
        self._background_tasks.add(task)

        def _done(done: asyncio.Task) -> None:
            self._background_tasks.discard(done)
            with contextlib.suppress(asyncio.CancelledError):
                exc = done.exception()
                if exc is not None:
                    log.error(
                        "Background task failed session=%s",
                        self.session_id,
                        exc_info=(type(exc), exc, exc.__traceback__),
                    )

        task.add_done_callback(_done)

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

            try:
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
            except Exception as e:
                self._send_error_ts(
                    code="RTE_FAILED",
                    event_type="rte_error",
                    retryable=False,
                    exc=e,
                    log_message="RTE dispatch failed",
                )

        try:
            RTE_EXECUTOR.submit(_run)
        except RuntimeError as e:
            self._send_error_ts(
                code="RTE_FAILED",
                event_type="rte_error",
                retryable=True,
                exc=e,
                log_message="RTE executor rejected work",
            )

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
            except Exception as e:
                await self._send_error(
                    code="STT_FAILED",
                    event_type="stt_error",
                    turn_id=turn_seq,
                    client_turn_id=client_turn_id,
                    input_mode=input_mode,
                    exc=e,
                    log_message="Partial STT failed",
                )
            finally:
                self._partial_task = None

        self._partial_task = asyncio.create_task(_runner())
        self._track_background_task(self._partial_task)

    def _synthesise_and_send(
        self,
        turn_seq: int,
        client_turn_id: Any,
        sentence_id: int,
        segment_id: int,
        is_last_segment: bool,
        text: str,
        pause: Any = None,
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

            if pause is not None:
                silence = pause_pcm(pause)
                if silence:
                    silence_frame = make_tts_binary_frame(sentence_id, segment_id, False, silence)
                    self._send_bytes_ts(silence_frame)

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
            self._send_bytes_ts(make_tts_binary_frame(sentence_id, segment_id, is_last_segment, b""))
            self._send_error_ts(
                code="TTS_FAILED",
                event_type="tts_error",
                turn_id=turn_seq,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                segment_id=segment_id,
                exc=e,
                log_message="TTS synthesis failed",
            )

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

            emitted_any_token = False
            emitted_text: list[str] = []
            active_tool_names: set[str] = set()
            tools_engine = models.get(TOOLS_ENGINE_KEY)
            if isinstance(tools_engine, ToolsEngine):
                initial_tools = await asyncio.to_thread(tools_engine.llm_tools, transcript, active_tool_names)
                active_tool_names.update(
                    tool["function"]["name"]
                    for tool in initial_tools
                    if tool["function"]["name"] != "search_tools"
                )
                await self._send_json({
                    "type": "tools_prefetched",
                    "turn_id": turn_seq,
                    "client_turn_id": client_turn_id,
                    "sentence_id": sentence_id,
                    "tools": sorted(active_tool_names),
                })

            for round_idx in range(MAX_TOOL_ROUNDS + 1):
                tools = (
                    tools_engine.llm_tools(transcript, active_tool_names)
                    if isinstance(tools_engine, ToolsEngine)
                    else None
                )
                stream = stream_llm_response(models, messages, tools=tools)
                round_text: list[str] = []
                tool_buffers: dict[int, dict[str, Any]] = {}
                finish_reason = None

                for chunk in stream:
                    choices = get_field(chunk, "choices") or []
                    if not choices:
                        continue
                    choice = choices[0]
                    finish_reason = get_field(choice, "finish_reason")
                    delta_obj = get_field(choice, "delta")
                    delta = get_field(delta_obj, "content") if delta_obj is not None else None
                    if delta:
                        if not emitted_any_token:
                            emitted_any_token = True
                            await self._send_json({
                                "type": "llm_first_token",
                                "turn_id": turn_seq,
                                "client_turn_id": client_turn_id,
                                "sentence_id": sentence_id,
                            })
                        round_text.append(delta)
                        emitted_text.append(delta)
                        await self._send_json({
                            "type": "llm_token",
                            "turn_id": turn_seq,
                            "client_turn_id": client_turn_id,
                            "token": delta,
                            "sentence_id": sentence_id,
                        })

                        for result in splitter.append(delta, final=False):
                            segment_id, tts_started = await self._dispatch_tts_segment(
                                turn_seq, client_turn_id, sentence_id, segment_id, False, result.text, tts_started, tts_futures, result.pause
                            )

                    for tool_delta in get_field(delta_obj, "tool_calls", []) or []:
                        index = int(get_field(tool_delta, "index", 0) or 0)
                        slot = tool_buffers.setdefault(
                            index,
                            {"id": None, "type": "function", "function": {"name": "", "arguments": ""}},
                        )
                        if get_field(tool_delta, "id"):
                            slot["id"] = get_field(tool_delta, "id")
                        if get_field(tool_delta, "type"):
                            slot["type"] = get_field(tool_delta, "type")
                        function = get_field(tool_delta, "function")
                        if function is not None:
                            if get_field(function, "name"):
                                slot["function"]["name"] += get_field(function, "name")
                            if get_field(function, "arguments"):
                                slot["function"]["arguments"] += get_field(function, "arguments")

                if not tool_buffers:
                    break

                if round_idx >= MAX_TOOL_ROUNDS:
                    await self._send_json({
                        "type": "tool_loop_stopped",
                        "turn_id": turn_seq,
                        "client_turn_id": client_turn_id,
                        "sentence_id": sentence_id,
                        "reason": "max_tool_rounds",
                    })
                    break

                tool_calls = []
                for idx in sorted(tool_buffers):
                    call = tool_buffers[idx]
                    if not call.get("id"):
                        call["id"] = f"call_{uuid4().hex}"
                    tool_calls.append(call)

                messages.append({
                    "role": "assistant",
                    "content": "".join(round_text).strip() or None,
                    "tool_calls": tool_calls,
                })

                for tool_call in tool_calls:
                    function = tool_call.get("function") or {}
                    tool_name = str(function.get("name") or "").strip()
                    raw_args = str(function.get("arguments") or "{}")
                    try:
                        args = json.loads(raw_args) if raw_args else {}
                        if not isinstance(args, dict):
                            raise ValueError("Tool arguments must be a JSON object")
                    except Exception as exc:
                        result = {"ok": False, "tool": tool_name, "error": f"Invalid tool arguments: {exc}"}
                    else:
                        await self._send_json({
                            "type": "tool_call_started",
                            "turn_id": turn_seq,
                            "client_turn_id": client_turn_id,
                            "sentence_id": sentence_id,
                            "tool_call_id": tool_call["id"],
                            "tool": tool_name,
                            "args": args,
                        })
                        if isinstance(tools_engine, ToolsEngine) and tool_name == "search_tools":
                            from BRAIN.tools_router import _log_tool_call, _log_tool_result
                            _log_tool_call(tool_name, "server", args)
                            result = tools_engine.search_tools(str(args.get("query") or transcript))
                            active_tool_names.update(tools_engine.discovered_names_from_result(result))
                            _log_tool_result(tool_name, "server", {"ok": True, "result": result})
                        elif isinstance(tools_engine, ToolsEngine):
                            result = await self._tools_router.route_tool(
                                tool_name=tool_name,
                                args=args,
                                metadata=tools_engine.tool_metadata(tool_name),
                                turn_id=turn_seq,
                                client_turn_id=client_turn_id,
                                sentence_id=sentence_id,
                                tool_call_id=tool_call["id"],
                            )
                        else:
                            result = {"ok": False, "tool": tool_name, "error": "Tools engine is not loaded"}

                    await self._send_json({
                        "type": "tool_call_finished",
                        "turn_id": turn_seq,
                        "client_turn_id": client_turn_id,
                        "sentence_id": sentence_id,
                        "tool_call_id": tool_call["id"],
                        "tool": tool_name,
                        "result": result,
                    })
                    messages.append({
                        "role": "tool",
                        "tool_call_id": tool_call["id"],
                        "name": tool_name,
                        "content": tool_result_content(result),
                    })

                if finish_reason != "tool_calls":
                    log.debug("Continuing after streamed tool buffers finish_reason=%s", finish_reason)

            flushed_segments = splitter.append("", final=True)
            for flush_index, result in enumerate(flushed_segments):
                is_last = flush_index == len(flushed_segments) - 1
                segment_id, tts_started = await self._dispatch_tts_segment(
                    turn_seq, client_turn_id, sentence_id, segment_id, is_last, result.text, tts_started, tts_futures, result.pause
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
            await self._send_error(
                code="LLM_FAILED",
                turn_id=turn_seq,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                exc=e,
                log_message="LLM/TTS pipeline failed",
            )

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
        pause: Any = None,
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
            pause,
        )
        tts_futures.append(fut)
        return segment_id + 1, tts_started

    async def on_audio(self, pcm_data: bytes):
        if not self._turn_started:
            if not self._warned_audio_without_turn:
                self._warned_audio_without_turn = True
                await self._send_error(
                    code="TURN_NOT_ACTIVE",
                    event_type="turn_rejected",
                    retryable=False,
                    log_message="Received audio before start_of_turn",
                )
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
            await self._send_error(
                code="AUDIO_TOO_SHORT",
                event_type="turn_ignored",
                retryable=False,
                turn_id=turn_seq,
                client_turn_id=client_turn_id,
                input_mode=input_mode,
            )
            return

        sentence_id = self._sentence_id
        self._sentence_id += 1

        stt_model = models.get(STT_MODEL_KEY)
        if stt_model is None:
            await self._send_error(
                code="STT_UNAVAILABLE",
                event_type="stt_error",
                turn_id=turn_seq,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                input_mode=input_mode,
                log_message="Final STT requested before model load",
            )
            return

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
        try:
            text = await self.loop.run_in_executor(STT_EXECUTOR, _final_stt)
        except Exception as e:
            await self._send_error(
                code="STT_FAILED",
                event_type="stt_error",
                turn_id=turn_seq,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                input_mode=input_mode,
                exc=e,
                log_message="Final STT failed",
            )
            return
        if not text:
            log.warning("Final STT returned empty transcript source=%s sentence=%d", source, sentence_id)
            await self._send_error(
                code="EMPTY_TRANSCRIPT",
                event_type="turn_ignored",
                retryable=False,
                turn_id=turn_seq,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                input_mode=input_mode,
            )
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
            await self._send_error(
                code="WAKE_NOT_CONFIRMED",
                event_type="turn_ignored",
                retryable=False,
                turn_id=turn_seq,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                input_mode=input_mode,
            )
            return

        if not llm_text:
            log.info("Ignoring sentence=%d because only the wake word was detected", sentence_id)
            await self._send_error(
                code="WAKE_ONLY",
                event_type="turn_ignored",
                retryable=False,
                turn_id=turn_seq,
                client_turn_id=client_turn_id,
                sentence_id=sentence_id,
                input_mode=input_mode,
            )
            return

        self._dispatch_rte(llm_text)
        self._track_background_task(
            asyncio.create_task(self._run_llm_tts(llm_text, turn_seq, client_turn_id, sentence_id))
        )

    async def cleanup(self):
        if self._stab_queue:
            self._stab_queue.cancel_all()
            self._stab_queue = None
        self._tools_router.cancel_pending()
        for task in list(self._background_tasks):
            task.cancel()
        if self._background_tasks:
            await asyncio.gather(*self._background_tasks, return_exceptions=True)

    async def on_start_of_turn(self, payload: dict[str, Any]) -> None:
        input_mode = normalize_input_mode(payload)
        client_turn_id = payload.get("turn_id")
        metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
        if self._sentence_buf:
            log.info("Resetting buffered audio bytes=%d due to new start_of_turn input_mode=%s", len(self._sentence_buf), input_mode)
        self._reset_audio_buffers()
        self._begin_turn(input_mode, client_turn_id=client_turn_id)
        log.info(
            "Wake sequence accepted session=%s turn=%s mode=%s wakeword=%s score=%s",
            self.session_id,
            client_turn_id,
            input_mode,
            metadata.get("wakeword"),
            metadata.get("wakeword_score"),
        )
        await self._send_json({
            "type": "turn_started",
            "turn_id": self._turn_seq,
            "client_turn_id": self._client_turn_id,
            "input_mode": self._turn_input_mode,
            "activation_mode": self._activation_mode,
            "wakeword": metadata.get("wakeword"),
            "wakeword_score": metadata.get("wakeword_score"),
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
            await self._send_error(
                code="AUDIO_TOO_SHORT",
                event_type="turn_ignored",
                retryable=False,
                turn_id=self._turn_seq,
                client_turn_id=client_turn_id,
                input_mode=input_mode,
            )
            return
        await self._finalize_turn(f"client:{reason}")


import time as _time


def _startup_step(label: str):
    """Log a startup step with a timestamp prefix for easy timing."""
    log.info("[STARTUP] %s", label)


@asynccontextmanager
async def lifespan(_: FastAPI):
    tunnel = None
    _t0 = _time.perf_counter()
    try:
        # ── Model loading ────────────────────────────────────────────
        _startup_step("Loading Whisper large-v3-turbo on CUDA...")
        load_stt_model(models)
        _startup_step("Whisper ready ✓")

        _startup_step("Loading Kokoro TTS...")
        load_tts_models(models)
        _startup_step(
            f"Kokoro ready ✓  english={ENGLISH_TTS_VOICE}  hindi={HINDI_TTS_VOICE}"
        )

        _startup_step("Loading Groq client...")
        load_groq_client(models)
        _startup_step("Groq client ready ✓")

        _startup_step("Loading tools engine...")
        load_tools_engine(models)
        _startup_step("Tools engine ready ✓")

        _startup_step("Loading RTE model...")
        load_rte_model(models)
        _startup_step("RTE model ready ✓")

        # ── ngrok tunnel ─────────────────────────────────────────────
        try:
            _startup_step("Connecting ngrok tunnel...")
            secrets = UserSecretsClient()
            ngrok_key = secrets.get_secret("NGROK_TOKEN")
            ngrok.set_auth_token(ngrok_key)
            tunnel = ngrok.connect(PORT)
            ws_url = tunnel.public_url.replace("http", "ws") + "/ws"
            elapsed = _time.perf_counter() - _t0
            sep = "=" * 60
            print(f"\n{sep}")
            print(f"  ✅  Server ready in {elapsed:.1f}s")
            print(f"  WebSocket : {ws_url}")
            print(f"  REST ping : {tunnel.public_url}/ping")
            print(f"{sep}\n")
        except Exception as e:
            log.warning("ngrok tunnel failed (server still reachable locally): %s", e)
            elapsed = _time.perf_counter() - _t0
            sep = "=" * 60
            print(f"\n{sep}")
            print(f"  ✅  Server ready in {elapsed:.1f}s  (no public tunnel)")
            print(f"  Local WebSocket : ws://localhost:{PORT}/ws")
            print(f"{sep}\n")

        yield

    except Exception as startup_err:
        # Surface startup failures clearly instead of silently exiting.
        log.exception("[STARTUP] FAILED – server will not start: %s", startup_err)
        raise

    finally:
        log.info("[SHUTDOWN] Shutting down server resources...")
        if tunnel is not None:
            with contextlib.suppress(Exception):
                ngrok.disconnect(tunnel.public_url)
        with contextlib.suppress(Exception):
            ngrok.kill()
        for name, executor in (
            ("stt", STT_EXECUTOR),
            ("tts", TTS_EXECUTOR),
            ("rte", RTE_EXECUTOR),
        ):
            log.info("[SHUTDOWN] Stopping %s executor", name)
            executor.shutdown(wait=False, cancel_futures=True)
        models.clear()
        log.info("[SHUTDOWN] Complete")


app = FastAPI(lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/ping")
async def ping():
    return JSONResponse(content={"status": "ok"}, status_code=200)


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    loop = asyncio.get_running_loop()
    session = PipelineSession(websocket, loop)
    log.info("Client connected session=%s", session.session_id)

    try:
        while True:
            try:
                msg = await websocket.receive()
            except RuntimeError as e:
                # Starlette raises RuntimeError when receive() is called after a
                # disconnect frame has already been processed.
                # Treat it as a clean disconnect to avoid noisy tracebacks.
                log.info("WS receive RuntimeError (treating as disconnect) session=%s: %s", session.session_id, e)
                break
            if "bytes" in msg and msg["bytes"]:
                await session.on_audio(msg["bytes"])
            elif "text" in msg and msg["text"]:
                try:
                    ctrl = json.loads(msg["text"])
                except json.JSONDecodeError as e:
                    await session._send_error(
                        code="BAD_REQUEST",
                        event_type="control_rejected",
                        retryable=False,
                        exc=e,
                        log_message="Malformed websocket control JSON",
                    )
                    continue

                if not isinstance(ctrl, dict):
                    await session._send_error(
                        code="BAD_REQUEST",
                        event_type="control_rejected",
                        retryable=False,
                        log_message="Non-object websocket control payload",
                    )
                    continue

                request_id = str(ctrl.get("request_id") or uuid4().hex[:12])
                try:
                    history = ctrl.get("chathistory", ctrl.get("chat_history"))
                    if history is not None:
                        session.update_chat_history(history)
                        log.debug("Updated chat history entries=%d session=%s", len(session._chat_history), session.session_id)

                    msg_type = ctrl.get("type")
                    if msg_type == "start_of_turn":
                        await session.on_start_of_turn(ctrl)
                    elif msg_type == "end_of_turn":
                        await session.on_end_of_turn(ctrl)
                    elif msg_type == "TOOL_RES":
                        accepted = session.on_tool_result(ctrl)
                        await session._send_json({
                            "type": "tool_result_received",
                            "request_id": request_id,
                            "tool_call_id": ctrl.get("tool_call_id"),
                            "accepted": accepted,
                        })
                    elif msg_type is not None:
                        await session._send_error(
                            code="BAD_REQUEST",
                            request_id=request_id,
                            event_type="control_rejected",
                            retryable=False,
                            log_message="Unknown websocket control type",
                            control_type=msg_type,
                        )
                except Exception as e:
                    await session._send_error(
                        code="INTERNAL_ERROR",
                        request_id=request_id,
                        exc=e,
                        log_message="Websocket control handling failed",
                    )
    except WebSocketDisconnect:
        log.info("Client disconnected session=%s", session.session_id)
    except Exception as e:
        log.exception("WS error session=%s: %s", session.session_id, e)
    finally:
        await session.cleanup()
        log.info("Client cleanup complete session=%s", session.session_id)


async def serve_async() -> None:
    config = uvicorn.Config(app, host=HOST, port=PORT, log_level="info")
    server = uvicorn.Server(config)
    await server.serve()


def main() -> asyncio.Task[None] | None:
    """Start the uvicorn server.

    * Normal Python execution (no running loop): blocks until the server stops.
    * Kaggle / Jupyter (IPython loop already running): creates a background
      task AND keeps it alive with a forward-compatible await helper so the
      cell does not return before the server is ready.

    Returns the Task when running inside an existing loop, None otherwise.
    """
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        # No running event loop – standard blocking start.
        asyncio.run(serve_async())
        return None

    # --- Kaggle / Jupyter path ---
    # An event loop is already running (IPython's).  We must NOT call
    # asyncio.run() here (it would raise).  Instead create a Task and then
    # await it so the cell blocks until the server exits.
    log.info("Detected running event loop (Kaggle/Jupyter); scheduling server task")
    task = loop.create_task(serve_async())

    # In a Jupyter-style environment we need to explicitly await the task so
    # the kernel does not return immediately and kill the ngrok tunnel.
    # We do this by re-entering the loop via nest_asyncio if available, or by
    # returning the task so the caller can await it.
    try:
        import nest_asyncio  # type: ignore
        nest_asyncio.apply(loop)
        loop.run_until_complete(task)
    except ImportError:
        log.info(
            "nest_asyncio not installed – returning Task for manual await."
            "  In your notebook cell do:  await main()  OR  install nest_asyncio."
        )

    return task


async def main_async() -> None:
    """Async entry point – use this in notebooks: await main_async()"""
    await serve_async()


if __name__ == "__main__":
    main()