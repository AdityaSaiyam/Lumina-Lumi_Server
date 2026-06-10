import logging
import re
import struct
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import emoji
import numpy as np
import torch
from kokoro import KPipeline
from num2words import num2words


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

SPLITTER_MIN_WORDS = 3   # hold a boundary segment unless it has at least this many words …
SPLITTER_MAX_WORDS = 15  # … but force-split after this many words even without punctuation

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
    PauseKind.MEDIUM: 180,
    PauseKind.LONG:   260,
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

_TTS_SAY_AS_WORD: frozenset[str] = frozenset({
    "NATO", "SCUBA", "RADAR", "LASER", "OPEC", "AIDS",
    "UNICEF", "UNESCO", "ASAP", "AWOL", "CAPTCHA", "OK",
})

_TTS_DIGIT_NAMES: dict[str, str] = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

_TTS_URL_RE = re.compile(
    r"https?://(?:www\.)?([a-zA-Z0-9\-]+(?:\.[a-zA-Z0-9\-]+)+)(?:/[^\s]*)?"
)
_TTS_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_TTS_MIXED_ALNUM_RE = re.compile(
    r"\b([A-Za-z]+[0-9][A-Za-z0-9]*|[A-Za-z0-9]*[0-9][A-Za-z]+)\b"
)
_TTS_MIXED_CASE_RE = re.compile(
    r"\b([A-Z][a-z]+(?:[A-Z][a-z]*)+[0-9]*|[a-z]+(?:[A-Z][a-zA-Z0-9]*)+)\b"
)
_TTS_ALLCAPS_RE = re.compile(r"\b([A-Z]{2,})\b")
_TTS_NUMBER_RE  = re.compile(
    r"(?<![a-zA-Z,])(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)(?![a-zA-Z%,])"
)

# Boundary characters that cause a split (NO commas).
# Maps the triggering character to the pause kind it produces.
_BOUNDARY_PAUSE: dict[str, PauseKind] = {
    ".":  PauseKind.MEDIUM,
    "।":  PauseKind.MEDIUM,
    "?":  PauseKind.LONG,
    "!":  PauseKind.LONG,
    ";":  PauseKind.SHORT,
    ":":  PauseKind.SHORT,
    "—":  PauseKind.SHORT,   # em-dash
    "–":  PauseKind.SHORT,   # en-dash used as pause
}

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
    is_sentence_end: bool              # True when split was at a punctuation boundary
    pause: PauseKind = PauseKind.NONE  # silence to inject after playback


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_tts_models(models: dict[str, Any]) -> dict[str, KPipeline]:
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
    Expects text already passed through expand_for_tts().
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

def _tts_digits_spoken(num_str: str) -> str:
    n = int(num_str)
    if n < 100:
        return num2words(n).replace("-", " ")
    return " ".join(_TTS_DIGIT_NAMES[d] for d in num_str)


def _tts_expand_camel_token(token: str) -> str:
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+", token)
    result: list[str] = []
    for part in parts:
        if part.isdigit():
            result.append(_tts_digits_spoken(part))
        elif part.isupper() and len(part) > 1:
            result.append(" ".join(part))
        else:
            result.append(part)
    return " ".join(result)


def _tts_expand_allcaps(word: str) -> str:
    if word in _TTS_SAY_AS_WORD:
        return word.capitalize()
    return " ".join(word)


def _tts_expand_percent(m: re.Match) -> str:
    val    = float(m.group(1))
    spoken = num2words(int(val)) if val == int(val) else num2words(val)
    return spoken.replace("-", " ") + " percent"


def _tts_expand_number(m: re.Match) -> str:
    raw = m.group(1).replace(",", "")
    try:
        if "." in raw:
            int_part, dec_part = raw.split(".", 1)
            int_spoken = num2words(int(int_part)).replace("-", " ")
            if len(dec_part) == 1:
                return f"{int_spoken} point {_TTS_DIGIT_NAMES[dec_part]}"
            dec_num = int(dec_part)
            if len(dec_part) <= 2:
                dec_spoken = "zero" if dec_num == 0 else num2words(dec_num).replace("-", " ")
                return f"{int_spoken} {dec_spoken}"
            return num2words(float(raw)).replace("-", " ")
        return num2words(int(raw)).replace("-", " ")
    except Exception:
        return m.group(0)


def _tts_normalize_url(m: re.Match) -> str:
    return " dot ".join(m.group(1).split("."))


# ---------------------------------------------------------------------------
# Core expansion pipeline — called only on COMPLETE text, never on fragments
# ---------------------------------------------------------------------------

def expand_for_tts(text: str) -> str:
    """
    Convert raw LLM output into a clean spoken-word string ready for Kokoro.
    Must only be called on complete words/sentences — never on a mid-word
    streaming fragment (see normalize_tts_fragment for why).
    """
    c = str(text or "").replace("\u00A0", " ")

    # 0 — strip markdown / code decoration
    c = SANITIZE_PATTERN.sub(" ", c)

    # 1 — remove emojis
    c = emoji.replace_emoji(c, replace="")

    # 2 — URLs → spoken domain
    c = _TTS_URL_RE.sub(_tts_normalize_url, c)

    # 3 — percentages (before generic number step)
    c = _TTS_PERCENT_RE.sub(_tts_expand_percent, c)

    # 4 — mixed alpha+digit tokens (ESP32, GPT4, USB3 …)
    c = _TTS_MIXED_ALNUM_RE.sub(lambda m: _tts_expand_camel_token(m.group(1)), c)

    # 5 — CamelCase tokens (ChatGPT, WiFi, OpenAI, iPhone …)
    c = _TTS_MIXED_CASE_RE.sub(lambda m: _tts_expand_camel_token(m.group(1)), c)

    # 6 — pure all-caps acronyms (USA, CPU, AI, UK …)
    #     Safe: steps 4–5 already lowercased everything they touched.
    c = _TTS_ALLCAPS_RE.sub(lambda m: _tts_expand_allcaps(m.group(1)), c)

    # 7 — standalone numbers
    c = _TTS_NUMBER_RE.sub(_tts_expand_number, c)

    # 8 — collapse whitespace
    c = re.sub(r"\s+", " ", c)
    return c.strip()


# ---------------------------------------------------------------------------
# Public normalisation API
# ---------------------------------------------------------------------------

def normalize_tts_text(text: str) -> str:
    """Full expansion + whitespace collapse. Use on a complete sentence/segment."""
    return re.sub(r"\s+", " ", expand_for_tts(text)).strip()


def normalize_tts_fragment(text: str) -> str:
    """
    Minimal cleanup for a mid-stream LLM token accumulated in the splitter buffer.

    Does NOT call expand_for_tts() — expansion only happens once per complete
    emitted segment.  Calling the expander on fragments would mangle words that
    arrive across multiple tokens (e.g. "Chat" + "GPT" → "Chat G P T" instead
    of the correct camel-expansion of the full "ChatGPT").
    """
    c = str(text or "").replace("\u00A0", " ")
    c = re.sub(r"[*`]", "", c)
    c = re.sub(r"\s+", " ", c)
    return c


# ---------------------------------------------------------------------------
# Streaming text splitter
# ---------------------------------------------------------------------------

class StreamingTextSplitter:
    """
    Accumulates raw LLM tokens and emits SplitterResult objects whenever a
    complete, speakable segment is ready.

    Splitting rules
    ───────────────
    • Split on sentence-ending punctuation: . ! ? ; : — – ।
    • Commas do NOT cause a split — they stay inside the segment and Kokoro
      handles the natural rhythmic pause itself.
    • Max segment length: SPLITTER_MAX_WORDS (hard cap, split even mid-sentence).
    • Min segment length: SPLITTER_MIN_WORDS — if a boundary segment is shorter,
      absorb it into the next one UNLESS the buffer itself is small or final=True,
      in which case emit it anyway (never suppress the last words of a response).
    • Each emitted segment carries a PauseKind so the playback thread can inject
      the right amount of silence after the audio plays out.

    The buffer holds RAW text.  expand_for_tts() is called exactly once per
    emitted segment so multi-token words are always expanded in full context.
    """

    def __init__(
        self,
        min_words: int = SPLITTER_MIN_WORDS,
        max_words: int = SPLITTER_MAX_WORDS,
    ):
        self.min_words = max(1, int(min_words))
        self.max_words = max(self.min_words, int(max_words))
        self.buffer    = ""   # raw accumulated text — NOT pre-expanded

    def reset(self) -> None:
        self.buffer = ""

    def append(self, text: str, final: bool = False) -> list[SplitterResult]:
        """
        Feed the next streaming token.

        Parameters
        ----------
        text  : raw LLM token (may be a partial word)
        final : True on the very last call for a turn — flushes everything left

        Returns a (possibly empty) list of SplitterResult ready for synthesis.
        """
        frag = normalize_tts_fragment(text)
        if frag:
            self.buffer += frag

        emitted: list[SplitterResult] = []

        # ── boundary-driven flush loop ────────────────────────────────────
        while True:
            hit = self._find_boundary(self.buffer, final=final)
            if hit is not None:
                end_offset, pause_kind = hit
                raw_segment = self.buffer[:end_offset]
                remainder   = self.buffer[end_offset:].lstrip()
                candidate   = normalize_tts_text(raw_segment)

                wc = len(candidate.split()) if candidate else 0

                # Segment is too short — hold it unless forced or buffer is small
                if (
                    candidate
                    and wc < self.min_words
                    and not final
                    and self._raw_wc(self.buffer) > self.min_words
                ):
                    # Don't split here; wait for more text to arrive
                    break

                self.buffer = remainder
                if candidate:
                    emitted.append(SplitterResult(
                        text=candidate,
                        is_sentence_end=True,
                        pause=pause_kind,
                    ))
                continue

            # ── hard word-count cap (no punctuation boundary found) ───────
            if self._raw_wc(self.buffer) > self.max_words:
                head, tail = self._hard_split(self.buffer)
                self.buffer = tail
                if head:
                    emitted.append(SplitterResult(
                        text=head,
                        is_sentence_end=False,
                        pause=PauseKind.NONE,
                    ))
                continue

            break

        # ── final flush — emit whatever remains ───────────────────────────
        if final:
            while self.buffer:
                if self._raw_wc(self.buffer) > self.max_words:
                    head, tail = self._hard_split(self.buffer)
                    is_last    = not tail
                    self.buffer = tail
                    if head:
                        emitted.append(SplitterResult(
                            text=head,
                            is_sentence_end=is_last,
                            pause=PauseKind.MEDIUM if is_last else PauseKind.NONE,
                        ))
                else:
                    head = normalize_tts_text(self.buffer)
                    self.buffer = ""
                    if head:
                        emitted.append(SplitterResult(
                            text=head,
                            is_sentence_end=True,
                            pause=PauseKind.NONE,  # last segment — no trailing silence needed
                        ))
                    break

        return emitted

    # ──────────────────────────────────────────────────────────────────────
    # Private helpers
    # ──────────────────────────────────────────────────────────────────────

    def _find_boundary(
        self, text: str, final: bool = False
    ) -> tuple[int, PauseKind] | None:
        """
        Scan *text* for the first valid split boundary.

        Returns (offset_after_boundary, PauseKind) or None.

        A boundary is one of the chars in _BOUNDARY_PAUSE followed by either:
          • whitespace (mid-buffer: clear sentence break), or
          • end-of-buffer and final=True.

        Decimal points that sit between two digits are skipped (e.g. "3.14").
        Commas are deliberately not in _BOUNDARY_PAUSE — they are not split
        points; Kokoro handles comma phrasing naturally.
        """
        if not text:
            return None

        i = 0
        while i < len(text):
            ch = text[i]

            if ch not in _BOUNDARY_PAUSE:
                i += 1
                continue

            # Special case: skip decimal points embedded in numbers
            if ch == "." and 0 < i < len(text) - 1:
                if text[i - 1].isdigit() and text[i + 1].isdigit():
                    i += 1
                    continue

            # Determine the pause kind from the first boundary char
            pause_kind = _BOUNDARY_PAUSE[ch]

            # Consume a run of consecutive boundary chars ("?!", "...", "—-")
            end = i + 1
            while end < len(text) and text[end] in _BOUNDARY_PAUSE:
                # Upgrade pause kind if a stronger punctuation follows
                follow_pause = _BOUNDARY_PAUSE.get(text[end], PauseKind.NONE)
                if follow_pause.value > pause_kind.value:
                    pause_kind = follow_pause
                end += 1

            if end >= len(text):
                # Boundary is at the very end of the buffer
                return (end, pause_kind) if final else None

            if text[end].isspace():
                return end, pause_kind

            # Boundary char not followed by whitespace (e.g. "e.g." mid-word)
            i = end
            continue

        return None

    def _hard_split(self, text: str) -> tuple[str, str]:
        """
        Force-split at max_words on word boundaries.
        Returns (head_expanded, tail_raw_words).
        The tail is returned as plain words (already expanded) so it can be
        re-joined into the buffer without double-expansion risk.
        """
        expanded = normalize_tts_text(text)
        words    = expanded.split()
        if len(words) <= self.max_words:
            return expanded, ""
        head = " ".join(words[: self.max_words])
        tail = " ".join(words[self.max_words :])
        return head, tail

    def _raw_wc(self, text: str) -> int:
        """Approximate word count from raw buffer (fast, no expansion)."""
        return len(text.split()) if text.strip() else 0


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
    *text*.  *text* must already be normalised (passed through expand_for_tts).
    """
    pipelines = models.get(TTS_PIPELINES_KEY, {})
    fallback  = models.get(TTS_PIPELINE_KEY)
    for chunk in split_tts_language_chunks(text):
        pipeline = pipelines.get(chunk.lang_code) or fallback
        if pipeline is None:
            raise RuntimeError(f"TTS pipeline unavailable for lang={chunk.lang_code}")
        generator = pipeline(chunk.text, voice=chunk.voice, speed=DEFAULT_SPEED)
        yield chunk, generator