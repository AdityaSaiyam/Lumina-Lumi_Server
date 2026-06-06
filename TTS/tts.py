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
DEFAULT_SPEED = 1.3

SANITIZE_PATTERN = re.compile(r"[*#_`~>\[\](){}|\\^]")
UPPERCASE_WORD_PATTERN = re.compile(r"\b[A-Z]{5,}\b")
TTS_CASE_OVERRIDES = {"STELLA": "Stella"}
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")
TTS_TOKEN_PATTERN = re.compile(r"[\u0900-\u097FA-Za-z0-9]+|[^\u0900-\u097FA-Za-z0-9]+")

# ---------------------------------------------------------------------------
# TTS expansion — acronyms, numbers, URLs, emojis
# ---------------------------------------------------------------------------

# Acronyms/abbreviations that are commonly spoken as a word rather than
# letter-by-letter (e.g. "Nato" not "N A T O").
_TTS_SAY_AS_WORD: frozenset[str] = frozenset({"NATO", "SCUBA", "RADAR", "LASER", "OPEC", "AIDS"})

# Digit names used when expanding numbers in technology tokens digit-by-digit.
_TTS_DIGIT_NAMES: dict[str, str] = {
    "0": "zero", "1": "one", "2": "two", "3": "three", "4": "four",
    "5": "five", "6": "six", "7": "seven", "8": "eight", "9": "nine",
}

# URL: capture the bare domain (without scheme / www. prefix / path).
_TTS_URL_RE = re.compile(
    r"https?://(?:www\.)?([a-zA-Z0-9\-]+(?:\.[a-zA-Z0-9\-]+)+)(?:/[^\s]*)?"
)

# "10%" / "99.5 %" — must run before the generic number pattern.
_TTS_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")

# Mixed alpha+digit tokens: ESP32, GPT4, M3, USB3, WPA2, IPv4, H264 …
_TTS_MIXED_ALNUM_RE = re.compile(
    r"\b([A-Za-z]+[0-9][A-Za-z0-9]*|[A-Za-z0-9]*[0-9][A-Za-z]+)\b"
)

# Mixed-case tokens that contain embedded capital runs: ChatGPT, WiFi, OpenAI, YouTube …
_TTS_MIXED_CASE_RE = re.compile(
    r"\b([A-Z][a-z]+(?:[A-Z][a-z]*)+[0-9]*|[a-z]+(?:[A-Z][a-zA-Z0-9]*)+)\b"
)

# Pure all-caps words of 2+ letters: USA, NASA, CPU, FAQ, HTTP …
_TTS_ALLCAPS_RE = re.compile(r"\b([A-Z]{2,})\b")

# Standalone numbers, including comma-grouped integers and decimals.
# Negative look-ahead/behind prevents matching mid-word digits and already-handled
# percentages (the % look-ahead) and unit suffixes like "3.7V".
_TTS_NUMBER_RE = re.compile(
    r"(?<![a-zA-Z,])(\d{1,3}(?:,\d{3})*(?:\.\d+)?|\d+(?:\.\d+)?)(?![a-zA-Z%,])"
)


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


# ---------------------------------------------------------------------------
# Expansion helpers (internal)
# ---------------------------------------------------------------------------

def _tts_digits_spoken(num_str: str) -> str:
    """Return the spoken form of a digit string found inside a tech token.

    Numbers below 100 are spoken naturally ("thirty two"); larger ones are
    read digit-by-digit ("two six four") because in tech context "H264" should
    sound like "H two six four", not "H two hundred sixty four".
    """
    n = int(num_str)
    if n < 100:
        return num2words(n).replace("-", " ")
    return " ".join(_TTS_DIGIT_NAMES[d] for d in num_str)


def _tts_expand_camel_token(token: str) -> str:
    """Split a CamelCase or mixed alpha-digit token into speakable parts.

    Examples::

        ChatGPT  -> Chat G P T
        WiFi     -> Wi Fi
        ESP32    -> E S P thirty two
        OpenAI   -> Open A I
        GPT4     -> G P T four
    """
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|[0-9]+", token)
    result: list[str] = []
    for part in parts:
        if part.isdigit():
            result.append(_tts_digits_spoken(part))
        elif part.isupper() and len(part) > 1:
            result.append(" ".join(list(part)))
        else:
            result.append(part)
    return " ".join(result)


def _tts_expand_allcaps(word: str) -> str:
    """Expand an all-caps acronym to letter-by-letter speech.

    Words in ``_TTS_SAY_AS_WORD`` are capitalised normally instead
    (e.g. NATO -> "Nato").
    """
    if word in _TTS_SAY_AS_WORD:
        return word.capitalize()
    return " ".join(list(word))


def _tts_expand_percent(m: re.Match) -> str:  # type: ignore[type-arg]
    """Replace "10%" with "ten percent"."""
    val = float(m.group(1))
    spoken = num2words(int(val)) if val == int(val) else num2words(val)
    return spoken.replace("-", " ") + " percent"


def _tts_expand_number(m: re.Match) -> str:  # type: ignore[type-arg]
    """Replace a standalone number with its spoken-word equivalent.

    Handles integers, comma-grouped integers, and decimals.  Decimal
    handling is version-aware: a single decimal digit uses "point X" while
    two-digit decimals (common in version strings like "3.10") are read
    naturally ("three ten").
    """
    raw = m.group(1).replace(",", "")
    try:
        if "." in raw:
            int_part, dec_part = raw.split(".", 1)
            int_spoken = num2words(int(int_part)).replace("-", " ")
            if len(dec_part) == 1:
                # Single decimal digit: "36.6" -> "thirty six point six"
                return f"{int_spoken} point {_TTS_DIGIT_NAMES[dec_part]}"
            dec_num = int(dec_part)
            if len(dec_part) <= 2:
                # Two-digit decimal: "3.10" -> "three ten", "2.0" -> "two zero"
                dec_spoken = "zero" if dec_num == 0 else num2words(dec_num).replace("-", " ")
                return f"{int_spoken} {dec_spoken}"
            # Longer decimals: delegate to num2words
            return num2words(float(raw)).replace("-", " ")
        return num2words(int(raw)).replace("-", " ")
    except Exception:
        return m.group(0)


def _tts_normalize_url(m: re.Match) -> str:  # type: ignore[type-arg]
    """Replace a URL with a spoken domain: ``https://google.com`` -> ``google dot com``."""
    domain = m.group(1)
    return " dot ".join(domain.split("."))


def expand_for_tts(text: str) -> str:
    """Convert raw text into a natural spoken form suitable for TTS synthesis.

    Transformations applied in order:

    1. Strip non-breaking spaces and markdown decoration (``*_#`` `` ` `` etc.)
       so that wrapped tokens like ``**NASA**`` are exposed cleanly.
    2. Remove emojis and other decorative Unicode symbols.
    3. Rewrite URLs as spoken domain strings ("google dot com").
    4. Expand percentages ("10%" -> "ten percent").
    5. Expand mixed alpha+digit tech tokens ("ESP32" -> "E S P thirty two").
    6. Expand mixed-case CamelCase tokens ("ChatGPT" -> "Chat G P T").
    7. Expand pure all-caps acronyms ("NASA" -> "N A S A").
    8. Expand standalone numbers ("125" -> "one hundred and twenty five").
    9. Collapse redundant whitespace.

    The function is safe for Hindi/English mixed text: Devanagari characters
    pass through untouched; only Latin, digit, and symbol tokens are affected.
    """
    # Step 0 — strip markdown decoration and normalise spaces first so that
    # tokens wrapped in markdown characters (e.g. **NASA**, _URL_) are clean
    # before the pattern matchers run.
    c = str(text or "").replace("\u00A0", " ")
    c = SANITIZE_PATTERN.sub(" ", c)

    # Step 1 — remove emojis and decorative Unicode
    c = emoji.replace_emoji(c, replace="")

    # Step 2 — URLs -> spoken domain
    c = _TTS_URL_RE.sub(_tts_normalize_url, c)

    # Step 3 — percentages (must precede the generic number pattern)
    c = _TTS_PERCENT_RE.sub(_tts_expand_percent, c)

    # Step 4 — mixed alpha+digit tokens (ESP32, GPT4, M3, USB3 …)
    c = _TTS_MIXED_ALNUM_RE.sub(lambda m: _tts_expand_camel_token(m.group(1)), c)

    # Step 5 — mixed-case CamelCase tokens (ChatGPT, WiFi, OpenAI …)
    c = _TTS_MIXED_CASE_RE.sub(lambda m: _tts_expand_camel_token(m.group(1)), c)

    # Step 6 — pure all-caps acronyms (USA, NASA, CPU, FAQ …)
    c = _TTS_ALLCAPS_RE.sub(lambda m: _tts_expand_allcaps(m.group(1)), c)

    # Step 7 — standalone numbers
    c = _TTS_NUMBER_RE.sub(_tts_expand_number, c)

    # Step 8 — collapse whitespace
    c = re.sub(r"\s+", " ", c)
    return c.strip()


def normalize_tts_text(text: str) -> str:
    """Full normalisation pipeline for a complete TTS utterance.

    Calls :func:`expand_for_tts` to produce natural spoken text, then applies
    a final whitespace collapse.  Markdown decoration and emoji removal are
    handled inside ``expand_for_tts`` so they do not need to be repeated here.
    """
    c = expand_for_tts(text)
    c = re.sub(r"\s+", " ", c)
    return c.strip()


def normalize_tts_fragment(text: str) -> str:
    """Normalise a streaming text fragment (preserves trailing whitespace).

    Identical to :func:`normalize_tts_text` but does *not* strip leading/
    trailing whitespace, which matters when concatenating fragments in the
    :class:`StreamingTextSplitter` buffer.
    """
    c = expand_for_tts(text)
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
            boundary = self._find_boundary(self.buffer, final=final)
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

    def _find_boundary(self, text, final: bool = False):
        """Return the index just past the first sentence-ending boundary in *text*.

        Boundary characters are ``.  !  ?  ।`` only — colons and semicolons are
        intentionally excluded so they do not cause mid-sentence splits.

        A dot (or any boundary char) qualifies only when the character that
        immediately follows it is either:

        * whitespace — a clear sentence break (``"hello. World"``)
        * the end of the buffer **and** ``final=True`` — the stream has ended

        When a boundary char lands at the very end of the buffer during
        streaming (``final=False``), we return ``None`` and wait for the next
        chunk.  This prevents ``"hello."`` from being split off before we know
        whether the next chunk starts with a space (new sentence) or a letter
        (continuation like ``"hello.world"``).

        A dot is also skipped when it sits between two digits (decimal point /
        version number) to avoid splitting ``"v3.14"`` or ``"99.5 percent"``.
        """
        if not text:
            return None
        boundary_chars = ".!?।"
        for idx, ch in enumerate(text):
            if ch not in boundary_chars:
                continue
            # Skip decimal points: digit.digit (e.g. "3.14", "v2.0")
            if ch == "." and 0 < idx < len(text) - 1:
                if text[idx - 1].isdigit() and text[idx + 1].isdigit():
                    continue
            # Consume any run of consecutive boundary chars ("?!" "..." etc.)
            end = idx + 1
            while end < len(text) and text[end] in boundary_chars:
                end += 1
            at_buffer_end = end >= len(text)
            if at_buffer_end:
                # Only treat end-of-buffer as a boundary when the stream is done.
                if final:
                    return end
                # Otherwise wait: we don't yet know if the next chunk starts
                # with a space (new sentence) or a letter (no real break).
                return None
            if text[end].isspace():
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