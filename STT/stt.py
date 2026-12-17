import os
from typing import Any

import numpy as np
from faster_whisper import WhisperModel


STT_MODEL_KEY = "stt"


def load_stt_model(models: dict[str, Any]) -> WhisperModel:
    model = WhisperModel(
        "large-v3-turbo",
        device=os.getenv("STT_DEVICE", "auto"),
        compute_type=os.getenv("STT_COMPUTE_TYPE", "default"),
    )
    models[STT_MODEL_KEY] = model
    return model


def pcm_to_float(raw: bytes) -> np.ndarray:
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe_sync(model: WhisperModel, audio_np: np.ndarray, beam_size: int = 1) -> str:
    segs, _ = model.transcribe(
        audio_np,
        beam_size=beam_size,
        language="en",
        condition_on_previous_text=False,
    )
    return " ".join(s.text for s in segs).strip()
