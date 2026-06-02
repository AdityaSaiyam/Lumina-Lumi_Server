import logging
import re
import struct
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from kokoro import KPipeline


log = logging.getLogger("pipeline")

TTS_PIPELINES_KEY = "tts_pipelines"
TTS_PIPELINE_KEY = "tts_pipeline"

TTS_SAMPLE_RATE = 24_000
ENGLISH_TTS_LANG = "a"
HINDI_TTS_LANG = "h"
ENGLISH_TTS_VOICE = "af_heart"
HINDI_TTS_VOICE = "hf_alpha"
DEFAULT_SPEED = 1.3

SANITIZE_PATTERN = re.compile(r"[*#_`~>\[\](){}|\\^]")
UPPERCASE_WORD_PATTERN = re.compile(r"\b[A-Z]{5,}\b")
TTS_CASE_OVERRIDES = {"STELLA": "Stella"}
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")
TTS_TOKEN_PATTERN = re.compile(r"[\u0900-\u097FA-Za-z0-9]+|[^\u0900-\u097FA-Za-z0-9]+")


@dataclass(frozen=True)
class TTSChunk:
    text: str
    lang_code: str
    voice: str


@dataclass
class TextSegment:
    sequence_id: int
    text: str
    is_complete: bool
    source: str = "stream"


def load_tts_models(models: dict[str, Any]) -> dict[str, KPipeline]:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipelines = {
        ENGLISH_TTS_LANG: KPipeline(lang_code=ENGLISH_TTS_LANG, device=device),
        HINDI_TTS_LANG: KPipeline(lang_code=HINDI_TTS_LANG, device=device),
    }
    models[TTS_PIPELINES_KEY] = pipelines
    models[TTS_PIPELINE_KEY] = pipelines[ENGLISH_TTS_LANG]

    for lang_code, voice, warmup_text in (
        (ENGLISH_TTS_LANG, ENGLISH_TTS_VOICE, "Hello."),
        (HINDI_TTS_LANG, HINDI_TTS_VOICE, "नमस्ते।"),
    ):
        log.info("Preloading Kokoro voice lang=%s voice=%s...", lang_code, voice)
        warmup = pipelines[lang_code](warmup_text, voice=voice, speed=DEFAULT_SPEED)
        next(warmup, None)

    return pipelines


def _tts_lang_for_token(token: str) -> str | None:
    has_devanagari = bool(DEVANAGARI_PATTERN.search(token))
    has_latin = bool(LATIN_PATTERN.search(token))
    if has_devanagari and not has_latin:
        return HINDI_TTS_LANG
    if has_latin and not has_devanagari:
        return ENGLISH_TTS_LANG
    return None


def _tts_voice_for_lang(lang_code: str) -> str:
    return HINDI_TTS_VOICE if lang_code == HINDI_TTS_LANG else ENGLISH_TTS_VOICE


def _dominant_tts_lang(text: str) -> str:
    devanagari_chars = len(DEVANAGARI_PATTERN.findall(text))
    latin_chars = len(LATIN_PATTERN.findall(text))
    return HINDI_TTS_LANG if devanagari_chars > latin_chars else ENGLISH_TTS_LANG


def split_tts_language_chunks(text: str) -> list[TTSChunk]:
    clean = normalize_tts_text(text)
    if not clean:
        return []

    dominant_lang = _dominant_tts_lang(clean)
    runs: list[tuple[str, str]] = []
    current_lang = dominant_lang
    current_parts: list[str] = []

    for token in TTS_TOKEN_PATTERN.findall(clean):
        token_lang = _tts_lang_for_token(token)
        if token_lang is None:
            current_parts.append(token)
            continue
        if current_parts and token_lang != current_lang:
            runs.append(("".join(current_parts).strip(), current_lang))
            current_parts = [token]
            current_lang = token_lang
        else:
            current_parts.append(token)
            current_lang = token_lang

    if current_parts:
        runs.append(("".join(current_parts).strip(), current_lang))

    merged: list[tuple[str, str]] = []
    for run_text, run_lang in runs:
        if not run_text:
            continue
        word_count = len(run_text.split())
        if merged and word_count <= 1 and run_lang != dominant_lang:
            prev_text, prev_lang = merged[-1]
            merged[-1] = (f"{prev_text} {run_text}".strip(), prev_lang)
        else:
            merged.append((run_text, run_lang))

    chunks = [TTSChunk(run_text, run_lang, _tts_voice_for_lang(run_lang)) for run_text, run_lang in merged]
    if len(chunks) > 1:
        log.debug("TTS language chunks: %s", [(c.lang_code, c.voice, c.text) for c in chunks])
    return chunks


def normalize_tts_case(text: str) -> str:
    clean = str(text or "")
    if not clean:
        return ""

    def replace(m):
        t = m.group(0)
        return TTS_CASE_OVERRIDES.get(t, t.capitalize())

    return UPPERCASE_WORD_PATTERN.sub(replace, clean)


def normalize_tts_text(text: str) -> str:
    c = str(text or "").replace("\u00A0", " ")
    c = SANITIZE_PATTERN.sub(" ", c)
    c = normalize_tts_case(c)
    c = re.sub(r"\s+", " ", c)
    return c.strip()


def normalize_tts_fragment(text: str) -> str:
    c = str(text or "").replace("\u00A0", " ")
    c = SANITIZE_PATTERN.sub(" ", c)
    c = normalize_tts_case(c)
    c = re.sub(r"\s+", " ", c)
    return c


class StreamingTextSplitter:
    def __init__(self, min_words: int = 3, max_words: int = 35):
        self.min_words = max(1, int(min_words))
        self.max_words = max(self.min_words, int(max_words))
        self.buffer = ""

    def reset(self):
        self.buffer = ""

    def append(self, text: str, final: bool = False):
        frag = normalize_tts_fragment(text)
        if frag:
            self.buffer += frag

        emitted = []
        while True:
            boundary = self._find_boundary(self.buffer)
            if boundary is not None:
                candidate = normalize_tts_text(self.buffer[:boundary])
                remainder = self.buffer[boundary:].lstrip()
                if (
                    candidate
                    and self._wc(candidate) < self.min_words
                    and not final
                    and self._wc(self.buffer) <= self.max_words
                ):
                    break
                self.buffer = remainder
                if candidate:
                    emitted.append((candidate, True))
                continue

            if self._wc(self.buffer) > self.max_words:
                head, tail = self._split(self.buffer)
                self.buffer = tail
                if head:
                    emitted.append((head, False))
                continue
            break

        if final:
            while self.buffer:
                if self._wc(self.buffer) > self.max_words:
                    head, tail = self._split(self.buffer)
                    is_last = not tail
                else:
                    head = normalize_tts_text(self.buffer)
                    tail = ""
                    is_last = True
                self.buffer = tail
                if head:
                    emitted.append((head, is_last))
                else:
                    break

        return emitted

    def _find_boundary(self, text):
        if not text:
            return None
        boundary_chars = ".!?।:;"
        for idx, ch in enumerate(text):
            if ch not in boundary_chars:
                continue
            if ch == "." and idx > 0 and idx + 1 < len(text):
                if text[idx - 1].isdigit() and text[idx + 1].isdigit():
                    continue
            end = idx + 1
            while end < len(text) and text[end] in boundary_chars:
                end += 1
            if end >= len(text) or text[end].isspace():
                return end
        return None

    def _split(self, text):
        clean = normalize_tts_text(text)
        words = clean.split()
        if len(words) <= self.max_words:
            return clean, ""
        return " ".join(words[: self.max_words]), " ".join(words[self.max_words :])

    def _wc(self, text) -> int:
        clean = normalize_tts_text(text)
        return len(clean.split()) if clean else 0


def float_to_pcm(audio: Any) -> bytes:
    if isinstance(audio, torch.Tensor):
        a = audio.detach().cpu().numpy()
    else:
        a = np.asarray(audio)
    a = np.clip(a, -1.0, 1.0)
    return (a * 32767).astype(np.int16).tobytes()


def make_tts_binary_frame(sentence_id: int, segment_id: int, is_last: bool, pcm: bytes) -> bytes:
    flags = 0x01 if is_last else 0x00
    header = struct.pack("<HHH", sentence_id & 0xFFFF, segment_id & 0xFFFF, flags)
    return header + pcm


def synthesize_tts_pcm(models: dict[str, Any], text: str):
    pipelines = models.get(TTS_PIPELINES_KEY, {})
    fallback = models.get(TTS_PIPELINE_KEY)
    for chunk in split_tts_language_chunks(text):
        pipeline = pipelines.get(chunk.lang_code) or fallback
        if pipeline is None:
            raise RuntimeError(f"TTS pipeline unavailable for lang={chunk.lang_code}")
        generator = pipeline(chunk.text, voice=chunk.voice, speed=DEFAULT_SPEED)
        yield chunk, generator
