import logging
import re
import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Any

import emoji
from num2words import num2words


if TYPE_CHECKING:
    from kokoro import KPipeline


log = logging.getLogger("pipeline")

TTS_PIPELINES_KEY = "tts_pipelines"
TTS_PIPELINE_KEY  = "tts_pipeline"

TTS_SAMPLE_RATE    = 24_000
ENGLISH_TTS_LANG   = "a"
HINDI_TTS_LANG     = "h"
ENGLISH_TTS_VOICE  = "af_heart"
HINDI_TTS_VOICE    = "hf_alpha"
DEFAULT_SPEED      = 1.1

# ---------------------------------------------------------------------------
# Splitter tuning — single source of truth
# ---------------------------------------------------------------------------

SPLITTER_MIN_WORDS = 3
SPLITTER_MAX_WORDS = 48

# Emotion names from Lumi Android's settings, plus common spellings of cheerful.
_MOOD = r"(?:calm|happy|excited|curious|sad|angry|sleepy|surprised|confused|affectionate|concerned|playful|cheerful|chearful)"
_MOOD_TAG = re.compile(rf"\[\s*{_MOOD}(?:(?:\s+and\s+|\s*[,/&]\s*){_MOOD})*\s*\]", re.I)
_SENTENCE_END = re.compile(r"""[.!?।॥…]+["'”’)]*(?=\s|$)""")
_ABBREVIATION = re.compile(r"(?:\b(?i:mr|mrs|ms|dr|prof|sr|jr|vs|e\.g|i\.e)|\b[A-Z]|(?:\b[A-Za-z]\.)+[A-Za-z])\.$")
_CLAUSE_END = re.compile(r"[,;:—–](?=\s)|(?<=\s)[—–](?=\S)")

# ---------------------------------------------------------------------------
# Human-like pause durations (ms) injected as PCM silence after each segment.
# These are added to whatever natural trailing silence Kokoro already produces.
# ---------------------------------------------------------------------------

class PauseKind(Enum):
    NONE        = 0    # no added silence (mid-sentence hard split)
    SHORT       = 1    # after semicolons, colons, em-dashes
    MEDIUM      = 2    # after sentence-ending . or ।
    LONG        = 3    # after ? or !  (speaker "lands" more)

PAUSE_MS: dict[PauseKind, int] = {
    PauseKind.NONE:   0,
    PauseKind.SHORT:  80,
    PauseKind.MEDIUM: 80,
    PauseKind.LONG:   120,
}

# ---------------------------------------------------------------------------
# Compile-time regex constants
# ---------------------------------------------------------------------------

SANITIZE_PATTERN      = re.compile(r"[*#_`~>\[\](){}|\\^]")
UPPERCASE_WORD_PATTERN = re.compile(r"\b[A-Z]{5,}\b")
TTS_CASE_OVERRIDES: dict[str, str] = {"STELLA": "Stella"}

DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN      = re.compile(r"[A-Za-z]")
TTS_TOKEN_PATTERN  = re.compile(r"[\u0900-\u097FA-Za-z0-9]+|[^\u0900-\u097FA-Za-z0-9]+")

_TTS_URL_RE = re.compile(
    r"https?://(?:www\.)?([a-zA-Z0-9\-]+(?:\.[a-zA-Z0-9\-]+)+)(?:/[^\s]*)?"
)
# Apply year phrasing to bare years and explicit calendar contexts. Leave
# quantities, prices, decimals, and model identifiers to the speech engine.
_YEAR_RE = re.compile(
    r"(?:^|\b(?:in|since|until|by|year|from|of|during|it is|it[’']s|it was)\s+)"
    r"(?P<year>(?:19|20)[1-9]\d)\b(?![.,]\d)",
    re.I,
)

# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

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


@dataclass(frozen=True)
class SplitterResult:
    """One emitted segment from StreamingTextSplitter."""
    text: str                          # fully expanded, ready for Kokoro
    source_text: str                   # original LLM slice for client events
    is_sentence_end: bool              # True when split was at a punctuation boundary
    pause: PauseKind = PauseKind.NONE  # silence to inject after playback


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_tts_models(models: dict[str, Any]) -> dict[str, "KPipeline"]:
    import torch
    from kokoro import KPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    pipelines = {
        ENGLISH_TTS_LANG: KPipeline(lang_code=ENGLISH_TTS_LANG, device=device),
        HINDI_TTS_LANG:   KPipeline(lang_code=HINDI_TTS_LANG,   device=device),
    }
    models[TTS_PIPELINES_KEY] = pipelines
    models[TTS_PIPELINE_KEY]  = pipelines[ENGLISH_TTS_LANG]

    for lang_code, voice, warmup_text in (
        (ENGLISH_TTS_LANG, ENGLISH_TTS_VOICE, "Hello."),
        (HINDI_TTS_LANG,   HINDI_TTS_VOICE,   "नमस्ते।"),
    ):
        log.info("Preloading Kokoro voice lang=%s voice=%s...", lang_code, voice)
        warmup = pipelines[lang_code](warmup_text, voice=voice, speed=DEFAULT_SPEED)
        next(warmup, None)

    return pipelines


# ---------------------------------------------------------------------------
# Language detection helpers
# ---------------------------------------------------------------------------

def _tts_lang_for_token(token: str) -> str | None:
    has_devanagari = bool(DEVANAGARI_PATTERN.search(token))
    has_latin      = bool(LATIN_PATTERN.search(token))
    if has_devanagari and not has_latin:
        return HINDI_TTS_LANG
    if has_latin and not has_devanagari:
        return ENGLISH_TTS_LANG
    return None


def _tts_voice_for_lang(lang_code: str) -> str:
    return HINDI_TTS_VOICE if lang_code == HINDI_TTS_LANG else ENGLISH_TTS_VOICE


def _dominant_tts_lang(text: str) -> str:
    devanagari_chars = len(DEVANAGARI_PATTERN.findall(text))
    latin_chars      = len(LATIN_PATTERN.findall(text))
    return HINDI_TTS_LANG if devanagari_chars > latin_chars else ENGLISH_TTS_LANG


def split_tts_language_chunks(text: str) -> list[TTSChunk]:
    """
    Split fully-normalised *text* into language-homogeneous TTSChunk objects.
    Expects text already passed through normalize_tts_text().
    """
    if not text:
        return []

    dominant_lang  = _dominant_tts_lang(text)
    current_lang   = dominant_lang
    current_parts: list[str] = []
    runs: list[tuple[str, str]] = []

    for token in TTS_TOKEN_PATTERN.findall(text):
        token_lang = _tts_lang_for_token(token)
        if token_lang is None:
            current_parts.append(token)
            continue
        if current_parts and token_lang != current_lang:
            runs.append(("".join(current_parts).strip(), current_lang))
            current_parts = [token]
            current_lang  = token_lang
        else:
            current_parts.append(token)
            current_lang = token_lang

    if current_parts:
        runs.append(("".join(current_parts).strip(), current_lang))

    # Absorb single-word minority-language islands into the previous run
    merged: list[tuple[str, str]] = []
    for run_text, run_lang in runs:
        if not run_text:
            continue
        if merged and len(run_text.split()) <= 1 and run_lang != dominant_lang:
            prev_text, prev_lang = merged[-1]
            merged[-1] = (f"{prev_text} {run_text}".strip(), prev_lang)
        elif merged and merged[-1][1] == run_lang:
            merged[-1] = (f"{merged[-1][0]} {run_text}", run_lang)
        else:
            merged.append((run_text, run_lang))

    chunks = [
        TTSChunk(run_text, run_lang, _tts_voice_for_lang(run_lang))
        for run_text, run_lang in merged
    ]
    if len(chunks) > 1:
        log.debug("TTS language chunks: %s", [(c.lang_code, c.voice, c.text) for c in chunks])
    return chunks


# ---------------------------------------------------------------------------
# Case normalisation (external helper)
# ---------------------------------------------------------------------------

def normalize_tts_case(text: str) -> str:
    clean = str(text or "")
    if not clean:
        return ""

    def _replace(m: re.Match) -> str:
        t = m.group(0)
        return TTS_CASE_OVERRIDES.get(t, t.capitalize())

    return UPPERCASE_WORD_PATTERN.sub(_replace, clean)


# ---------------------------------------------------------------------------
# Expansion helpers
# ---------------------------------------------------------------------------

def normalize_tts_text(text: str) -> str:
    """Prepare one complete segment for speech while preserving ordinary spelling."""
    clean = SANITIZE_PATTERN.sub(" ", _MOOD_TAG.sub(" ", text))
    clean = emoji.replace_emoji(clean, replace="")
    clean = _TTS_URL_RE.sub(lambda match: match[1].replace(".", " dot "), clean)
    clean = re.sub(r"\s+", " ", clean).strip()

    def speak_year(match: re.Match) -> str:
        year = match["year"]
        if match.start("year") == 0 and re.match(r"\s+\w", clean[match.end():]):
            return match[0]
        spoken = f"{num2words(int(year[:2]))} {num2words(int(year[2:]))}"
        return match[0][:-4] + spoken.replace("-", " ")

    if not DEVANAGARI_PATTERN.search(clean):
        clean = _YEAR_RE.sub(speak_year, clean)
    return re.sub(r" +([.,!?;:।॥…])", r"\1", clean)


# ---------------------------------------------------------------------------
# Streaming text splitter
# ---------------------------------------------------------------------------

class StreamingTextSplitter:
    """Keep sentences together and retain unfinished words and tags across deltas."""

    def __init__(self, min_words: int = SPLITTER_MIN_WORDS, max_words: int = SPLITTER_MAX_WORDS):
        self.min_words = max(1, int(min_words))
        self.max_words = max(self.min_words, int(max_words))
        self.reset()

    def reset(self) -> None:
        self.buffer = ""
        self.pending_bracket = ""

    def append(self, text: str, final: bool = False) -> list[SplitterResult]:
        fragment = self.pending_bracket + text
        self.pending_bracket = ""
        opening = fragment.rfind("[")
        if not final and opening > fragment.rfind("]") and len(fragment) - opening <= 128:
            self.pending_bracket = fragment[opening:]
            fragment = fragment[:opening]
        self.buffer += fragment

        emitted = []
        while self.buffer:
            masked = _MOOD_TAG.sub(lambda m: " " * len(m[0]), self.buffer)
            words = list(re.finditer(r"\S+", masked))
            limit = words[self.max_words - 1].end() if len(words) > self.max_words else None
            end = None
            pause = PauseKind.NONE
            sentence_end = False
            for match in _SENTENCE_END.finditer(masked):
                if limit is not None and match.end() > limit:
                    break
                head = masked[:match.end()]
                if not final and not masked[match.end():].strip():
                    break
                if len(head.split()) < self.min_words or _ABBREVIATION.search(head):
                    continue
                end = match.end() if masked[match.end():].strip() else len(masked)
                sentence_end = True
                if masked[end:].strip():
                    pause = PauseKind.LONG if any(c in match[0] for c in "?!") else PauseKind.MEDIUM
                break

            if end is None:
                if limit is not None:
                    # Prefer a nearby clause ending over cutting a phrase at the cap.
                    start = words[self.max_words // 2].start()
                    clauses = list(_CLAUSE_END.finditer(masked, start, limit + 1))
                    end = clauses[-1].end() if clauses else limit
                elif final:
                    end = len(masked)
                    sentence_end = True
                else:
                    break

            source = self.buffer[:end]
            spoken = normalize_tts_text(source)
            self.buffer = self.buffer[end:]
            if spoken:
                emitted.append(SplitterResult(spoken, source, sentence_end, pause))
        return emitted


# ---------------------------------------------------------------------------
# PCM helpers
# ---------------------------------------------------------------------------

def silence_pcm(duration_ms: int, sample_rate: int = TTS_SAMPLE_RATE) -> bytes:
    """Generate *duration_ms* milliseconds of int16 silence."""
    n = int(sample_rate * duration_ms / 1000)
    return b"\x00\x00" * n


def pause_pcm(pause_kind: PauseKind) -> bytes:
    """Return the correct silence PCM for a given PauseKind."""
    ms = PAUSE_MS.get(pause_kind, 0)
    return silence_pcm(ms) if ms > 0 else b""


def float_to_pcm(audio: Any) -> bytes:
    import numpy as np
    import torch

    if isinstance(audio, torch.Tensor):
        a = audio.detach().cpu().numpy()
    else:
        a = np.asarray(audio)
    a = np.clip(a, -1.0, 1.0)
    return (a * 32767).astype(np.int16).tobytes()


def make_tts_binary_frame(sentence_id: int, segment_id: int, is_last: bool, pcm: bytes) -> bytes:
    flags  = 0x01 if is_last else 0x00
    header = struct.pack("<HHH", sentence_id & 0xFFFF, segment_id & 0xFFFF, flags)
    return header + pcm


# ---------------------------------------------------------------------------
# Synthesis entry point
# ---------------------------------------------------------------------------

def synthesize_tts_pcm(models: dict[str, Any], text: str):
    """
    Yield (TTSChunk, generator) pairs for each language-homogeneous run in
    *text*.  *text* must already be normalised (passed through normalize_tts_text).
    """
    pipelines = models.get(TTS_PIPELINES_KEY, {})
    fallback  = models.get(TTS_PIPELINE_KEY)
    for chunk in split_tts_language_chunks(text):
        pipeline = pipelines.get(chunk.lang_code) or fallback
        if pipeline is None:
            raise RuntimeError(f"TTS pipeline unavailable for lang={chunk.lang_code}")
        generator = pipeline(chunk.text, voice=chunk.voice, speed=DEFAULT_SPEED)
        yield chunk, generator