"""Optional ASR intelligibility check (vosk, CPU).  Everything degrades gracefully when vosk or a model is absent."""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np

DEFAULT_MODEL = os.environ.get("VOSK_MODEL", "/workspace/speech-data/vosk-model-small-en-us-0.15")


def available(model_path: Optional[str] = None) -> bool:
    try:
        import vosk  # noqa: F401
    except Exception:
        return False
    return Path(model_path or DEFAULT_MODEL).exists()


_MODEL = {}


def transcribe(audio, sr, model_path: Optional[str] = None) -> str:
    import vosk
    from scipy.signal import resample_poly
    from math import gcd
    vosk.SetLogLevel(-1)
    mp = model_path or DEFAULT_MODEL
    if mp not in _MODEL:
        _MODEL[mp] = vosk.Model(mp)
    x = np.asarray(audio, dtype=np.float64)
    g = gcd(16000, int(sr))
    y = resample_poly(x, 16000 // g, int(sr) // g)
    y = np.concatenate([np.zeros(3200), y, np.zeros(8000)])
    pcm = (np.clip(y, -1, 1) * 32767 * 0.9 / max(1e-9, np.max(np.abs(y)))).astype("<i2").tobytes()
    rec = vosk.KaldiRecognizer(_MODEL[mp], 16000)
    for i in range(0, len(pcm), 8000):
        rec.AcceptWaveform(pcm[i:i + 8000])
    return json.loads(rec.FinalResult()).get("text", "")


def wer(ref: str, hyp: str, cap: float = 1.0) -> float:
    """Word error rate, capped at ``cap`` per utterance (insertions from ASR hallucination can exceed 1)."""
    r, h = normalize(ref).split(), normalize(hyp).split()
    d = np.arange(len(h) + 1)
    for i in range(1, len(r) + 1):
        prev, d = d.copy(), np.zeros(len(h) + 1, dtype=int)
        d[0] = i
        for j in range(1, len(h) + 1):
            d[j] = min(prev[j] + 1, d[j - 1] + 1, prev[j - 1] + (r[i - 1] != h[j - 1]))
    return min(cap, float(d[-1]) / max(1, len(r)))


# ---------------------------------------------------------------- faster-whisper (tiny.en, CPU int8)
WHISPER_DIR = os.environ.get("WHISPER_DIR", "/workspace/speech-data/whisper")
_WH = {}


def whisper_available() -> bool:
    try:
        import faster_whisper  # noqa: F401
    except Exception:
        return False
    return Path(WHISPER_DIR).exists()


def _to16k(audio, sr):
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(16000, int(sr))
    return resample_poly(np.asarray(audio, dtype=np.float64), 16000 // g, int(sr) // g).astype(np.float32)


def transcribe_whisper(audio, sr, model_size: str = "tiny.en") -> str:
    from faster_whisper import WhisperModel
    if model_size not in _WH:
        _WH[model_size] = WhisperModel(model_size, device="cpu", compute_type="int8", download_root=WHISPER_DIR)
    y = _to16k(audio, sr)
    y = np.concatenate([np.zeros(3200, np.float32), y / max(1e-9, float(np.max(np.abs(y)))) * 0.9, np.zeros(3200, np.float32)])
    segs, _ = _WH[model_size].transcribe(y, language="en", beam_size=5, condition_on_previous_text=False,
                                         no_repeat_ngram_size=3, temperature=0.0, without_timestamps=True)
    import re
    return re.sub(r"[^a-z0-9' ]", "", " ".join(s.text for s in segs).lower().replace("-", " ")).strip()


def normalize(text: str) -> str:
    import re
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9' ]", " ", text.lower())).strip()
