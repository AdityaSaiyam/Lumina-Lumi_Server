import logging
import re
import struct
from dataclasses import dataclass
from typing import Any

import emoji
import numpy as np
import torch
from kokoro import KPipeline
from num2words import num2words


log = logging.getLogger("pipeline")

TTS_PIPELINES_KEY = "tts_pipelines"
TTS_PIPELINE_KEY = "tts_pipeline"

TTS_SAMPLE_RATE = 24_000
ENGLISH_TTS_LANG = "a"
HINDI_TTS_LANG = "h"
ENGLISH_TTS_VOICE = "af_heart"
HINDI_TTS_VOICE = "hf_alpha"
DEFAULT_SPEED = 1.1

# ---------------------------------------------------------------------------
# Compile-time constants
# ---------------------------------------------------------------------------

# Characters stripped before any other processing (markdown / code noise)
SANITIZE_PATTERN = re.compile(r"[*#_`~>\[\](){}|\\^]")

# Only capitalise runs of 5+ uppercase letters that are NOT already handled
# by the acronym expander below.  Used by normalize_tts_case() only.
UPPERCASE_WORD_PATTERN = re.compile(r"\b[A-Z]{5,}\b")

# Per-word overrides: keep these exactly as-is instead of capitalising them.
TTS_CASE_OVERRIDES: dict[str, str] = {"STELLA": "Stella"}

# Script-detection helpers for language chunking
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN      = re.compile(r"[A-Za-z]")
TTS_TOKEN_PATTERN  = re.compile(r"[\u0900-\u097FA-Za-z0-9]+|[^\u0900-\u097FA-Za-z0-9]+")

# ---------------------------------------------------------------------------
# Acronym / expansion tables
# ---------------------------------------------------------------------------

# These all-caps strings are pronounced as a word, not spelled out letter by letter.
_TTS_SAY_AS_WORD: frozenset[str] = frozenset({
    "NATO", "SCUBA", "RADAR", "LASER", "OPEC", "AIDS",
    "UNICEF", "UNESCO", "ASAP", "AWOL", "CAPTCHA",
    "OK",   # very common — say "okay", not "O K"
})

_TTS_DIGIT_NAMES: dict[str, str] = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

# ---------------------------------------------------------------------------
# Regex patterns used inside expand_for_tts()
# Applied in the strict order defined in that function — do not reorder.
# ---------------------------------------------------------------------------

_TTS_URL_RE = re.compile(
    r"https?://(?:www\.)?([a-zA-Z0-9\-]+(?:\.[a-zA-Z0-9\-]+)+)(?:/[^\s]*)?"
)

_TTS_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")

# Mixed alpha+digit tokens: ESP32, GPT4, M3, USB3, H2O …
_TTS_MIXED_ALNUM_RE = re.compile(
    r"\b([A-Za-z]+[0-9][A-Za-z0-9]*|[A-Za-z0-9]*[0-9][A-Za-z]+)\b"
)

# CamelCase / mixed-case proper nouns: ChatGPT, WiFi, OpenAI, iPhone, eBay …
# Intentionally conservative — requires at least one lowercase letter so that
# plain ALL-CAPS words fall through to the acronym step instead.
_TTS_MIXED_CASE_RE = re.compile(
    r"\b([A-Z][a-z]+(?:[A-Z][a-z]*)+[0-9]*|[a-z]+(?:[A-Z][a-zA-Z0-9]*)+)\b"
)

# Pure all-caps acronyms: USA, NASA, CPU, FAQ, AI, UK …
# Minimum 2 chars.  Words in _TTS_SAY_AS_WORD are kept as words; everything
# else gets letter-spelled.
# IMPORTANT: this runs AFTER the camel-case step, so it will never re-process
# text that was already expanded (expanded text contains lowercase letters /
# spaces and therefore won't match \b[A-Z]{2,}\b).
_TTS_ALLCAPS_RE = re.compile(r"\b([A-Z]{2,})\b")

# Standalone numbers (integers and decimals).
# Negative lookbehind/lookahead prevents matching numbers that are already
# part of a mixed-alnum token (handled above) or a percentage (handled above).
_TTS_NUMBER_RE = re.compile(
    r"(?<![a-zA-Z,])(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)(?![a-zA-Z%,])"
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
    Call this on text that has already passed through expand_for_tts() so that
    the script-detection logic sees the final spoken form.
    """
    if not text:
        return []

    dominant_lang  = _dominant_tts_lang(text)
    runs: list[tuple[str, str]] = []
    current_lang   = dominant_lang
    current_parts: list[str] = []

    for token in TTS_TOKEN_PATTERN.findall(text):
        token_lang = _tts_lang_for_token(token)
        if token_lang is None:
            # Punctuation / whitespace — keep with current run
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

    # Absorb single-word minority-language islands into the previous run so we
    # don't create a new Kokoro pipeline call for one foreign word.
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

    chunks = [
        TTSChunk(run_text, run_lang, _tts_voice_for_lang(run_lang))
        for run_text, run_lang in merged
    ]
    if len(chunks) > 1:
        log.debug("TTS language chunks: %s", [(c.lang_code, c.voice, c.text) for c in chunks])
    return chunks


# ---------------------------------------------------------------------------
# Case normalisation (used externally; not part of expand_for_tts pipeline)
# ---------------------------------------------------------------------------

def normalize_tts_case(text: str) -> str:
    """Capitalise long ALL-CAPS words that escaped the acronym expander."""
    clean = str(text or "")
    if not clean:
        return ""

    def _replace(m: re.Match) -> str:
        t = m.group(0)
        return TTS_CASE_OVERRIDES.get(t, t.capitalize())

    return UPPERCASE_WORD_PATTERN.sub(_replace, clean)


# ---------------------------------------------------------------------------
# Expansion helpers — each called exactly once per token type
# ---------------------------------------------------------------------------

def _tts_digits_spoken(num_str: str) -> str:
    """Speak a digit string: small numbers as words, larger ones digit-by-digit."""
    n = int(num_str)
    if n < 100:
        return num2words(n).replace("-", " ")
    return " ".join(_TTS_DIGIT_NAMES[d] for d in num_str)


def _tts_expand_camel_token(token: str) -> str:
    """
    Split a CamelCase or mixed-alnum token into speakable parts.
    e.g.  "ChatGPT" → "Chat G P T"
          "ESP32"   → "E S P thirty two"
          "iPhone"  → "i Phone"
    """
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+", token)
    result: list[str] = []
    for part in parts:
        if part.isdigit():
            result.append(_tts_digits_spoken(part))
        elif part.isupper() and len(part) > 1:
            # Multi-char uppercase block inside a camel token → spell it out
            result.append(" ".join(part))
        else:
            result.append(part)
    return " ".join(result)


def _tts_expand_allcaps(word: str) -> str:
    """
    Expand a pure all-caps word.
    Words in _TTS_SAY_AS_WORD are returned title-cased (spoken as a word).
    Everything else is letter-spelled: "CPU" → "C P U".
    """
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
                # "36.6" → "thirty six point six"
                return f"{int_spoken} point {_TTS_DIGIT_NAMES[dec_part]}"
            dec_num = int(dec_part)
            if len(dec_part) <= 2:
                # "3.10" → "three ten",  "2.00" → "two zero"
                dec_spoken = "zero" if dec_num == 0 else num2words(dec_num).replace("-", " ")
                return f"{int_spoken} {dec_spoken}"
            # Longer decimals — delegate to num2words
            return num2words(float(raw)).replace("-", " ")
        return num2words(int(raw)).replace("-", " ")
    except Exception:
        return m.group(0)


def _tts_normalize_url(m: re.Match) -> str:
    domain = m.group(1)
    return " dot ".join(domain.split("."))


# ---------------------------------------------------------------------------
# Core expansion pipeline — called only on COMPLETE text, never on fragments
# ---------------------------------------------------------------------------

def expand_for_tts(text: str) -> str:
    """
    Convert raw LLM output into a clean spoken-word string ready for Kokoro.

    Rules
    ─────
    • Must only be called on complete words/sentences, never on a mid-word
      streaming fragment.  The StreamingTextSplitter accumulates raw text and
      calls this once per emitted segment.
    • Steps are ordered carefully: each step's output must not accidentally
      re-trigger a later step.  In particular, the allcaps step (6) runs after
      camel expansion (4–5) so it never sees already-expanded text.
    """
    c = str(text or "").replace("\u00A0", " ")

    # 0 — strip markdown / code-block decoration
    c = SANITIZE_PATTERN.sub(" ", c)

    # 1 — remove emojis and other decorative Unicode
    c = emoji.replace_emoji(c, replace="")

    # 2 — URLs → spoken domain  ("https://example.com/x" → "example dot com")
    c = _TTS_URL_RE.sub(_tts_normalize_url, c)

    # 3 — percentages, before the generic number step
    c = _TTS_PERCENT_RE.sub(_tts_expand_percent, c)

    # 4 — mixed alpha+digit tokens (ESP32, GPT4, USB3 …)
    c = _TTS_MIXED_ALNUM_RE.sub(lambda m: _tts_expand_camel_token(m.group(1)), c)

    # 5 — CamelCase / mixed-case tokens (ChatGPT, WiFi, OpenAI, iPhone …)
    c = _TTS_MIXED_CASE_RE.sub(lambda m: _tts_expand_camel_token(m.group(1)), c)

    # 6 — pure all-caps acronyms (USA, CPU, AI, UK …)
    #     Safe here: steps 4–5 already lowercased everything they touched,
    #     so this regex only matches tokens that were ALL-CAPS in the original.
    c = _TTS_ALLCAPS_RE.sub(lambda m: _tts_expand_allcaps(m.group(1)), c)

    # 7 — standalone numbers
    c = _TTS_NUMBER_RE.sub(_tts_expand_number, c)

    # 8 — collapse any whitespace runs introduced above
    c = re.sub(r"\s+", " ", c)
    return c.strip()


# ---------------------------------------------------------------------------
# Public normalisation API
# ---------------------------------------------------------------------------

def normalize_tts_text(text: str) -> str:
    """
    Full expansion + whitespace collapse.  Use on a complete sentence/segment
    immediately before passing text to Kokoro.
    """
    return re.sub(r"\s+", expand_for_tts(text), " ").strip() if False else \
           re.sub(r"\s+", " ", expand_for_tts(text)).strip()


def normalize_tts_fragment(text: str) -> str:
    """
    Minimal cleanup for a mid-stream LLM token being accumulated in the
    splitter buffer.

    IMPORTANT — this intentionally does NOT call expand_for_tts().
    Calling the full expander on fragments causes words that span multiple
    tokens (e.g. "Chat" + "GPT" arriving separately) to be processed as two
    independent tokens, producing garbled output like "Chat G P T" instead of
    the correct "Chat G P T" that the camel expander would produce on the full
    "ChatGPT" token.  Expansion happens once per complete emitted segment
    inside StreamingTextSplitter.append().
    """
    c = str(text or "").replace("\u00A0", " ")
    # Only strip the most disruptive markdown characters that could confuse
    # the boundary detector; leave everything else for the full expander.
    c = re.sub(r"[*`]", "", c)
    c = re.sub(r"\s+", " ", c)
    return c


# ---------------------------------------------------------------------------
# Streaming text splitter
# ---------------------------------------------------------------------------

class StreamingTextSplitter:
    """
    Accumulates raw LLM tokens and emits (text, is_sentence_boundary) tuples
    whenever a complete, speakable segment is ready.

    The buffer holds RAW text.  expand_for_tts() is called exactly once per
    emitted segment (inside normalize_tts_text), ensuring that multi-token
    words are always expanded in their complete form.
    """

    def __init__(self, min_words: int = 3, max_words: int = 35):
        self.min_words = max(1, int(min_words))
        self.max_words = max(self.min_words, int(max_words))
        self.buffer    = ""   # raw accumulated text — NOT pre-expanded

    def reset(self) -> None:
        self.buffer = ""

    def append(self, text: str, final: bool = False) -> list[tuple[str, bool]]:
        """
        Feed the next streaming token.  Returns a (possibly empty) list of
        (expanded_text, is_sentence_end) pairs ready for TTS synthesis.

        Parameters
        ----------
        text  : raw LLM token (may be a partial word)
        final : True on the very last call for a turn; flushes the buffer
        """
        # Accumulate with only minimal fragment cleanup — NO full expansion.
        frag = normalize_tts_fragment(text)
        if frag:
            self.buffer += frag

        emitted: list[tuple[str, bool]] = []

        # --- sentence-boundary flush loop ---
        while True:
            boundary = self._find_boundary(self.buffer, final=final)
            if boundary is not None:
                raw_segment = self.buffer[:boundary]
                remainder   = self.buffer[boundary:].lstrip()

                # Expand the complete raw segment once
                candidate = normalize_tts_text(raw_segment)

                # Hold back very short sentences unless we're forced or done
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

            # --- hard word-count split when no boundary found ---
            if self._wc(self.buffer) > self.max_words:
                head, tail = self._split(self.buffer)
                self.buffer = tail
                if head:
                    emitted.append((head, False))
                continue

            break

        # --- final flush ---
        if final:
            while self.buffer:
                if self._wc(self.buffer) > self.max_words:
                    head, tail = self._split(self.buffer)
                    is_last    = not tail
                else:
                    head    = normalize_tts_text(self.buffer)
                    tail    = ""
                    is_last = True
                self.buffer = tail
                if head:
                    emitted.append((head, is_last))
                else:
                    break

        return emitted

    # ------------------------------------------------------------------
    # Private helpers — operate on RAW buffer text
    # ------------------------------------------------------------------

    def _find_boundary(self, text: str, final: bool = False) -> int | None:
        """
        Return the byte offset just after the first sentence boundary, or None.

        A boundary is a run of .!?। followed by whitespace (or end-of-buffer
        when final=True).  Decimal points inside numbers are skipped.
        """
        if not text:
            return None
        boundary_chars = ".!?।"
        for idx, ch in enumerate(text):
            if ch not in boundary_chars:
                continue
            # Skip decimal points between digits ("3.14", "v2.0")
            if ch == "." and 0 < idx < len(text) - 1:
                if text[idx - 1].isdigit() and text[idx + 1].isdigit():
                    continue
            # Consume a run of consecutive boundary chars ("?!", "…")
            end = idx + 1
            while end < len(text) and text[end] in boundary_chars:
                end += 1
            if end >= len(text):
                return end if final else None
            if text[end].isspace():
                return end
        return None

    def _split(self, text: str) -> tuple[str, str]:
        """
        Hard-split raw text at max_words by expanding once and re-splitting.
        Returns (head_expanded, tail_raw).
        """
        expanded = normalize_tts_text(text)
        words    = expanded.split()
        if len(words) <= self.max_words:
            return expanded, ""
        return " ".join(words[: self.max_words]), " ".join(words[self.max_words :])

    def _wc(self, text: str) -> int:
        """Word count of the expanded form of *text*."""
        expanded = normalize_tts_text(text)
        return len(expanded.split()) if expanded else 0


# ---------------------------------------------------------------------------
# PCM helpers
# ---------------------------------------------------------------------------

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