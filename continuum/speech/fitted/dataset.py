"""LJSpeech subset loader (public domain; https://keithito.com/LJ-Speech-Dataset/).

The raw audio is NOT stored in the repo.  ``tools/fetch_ljspeech_subset.py`` streams the first ~260 MB of the
official .tar.bz2 (1.2k clips scattered across the corpus), nothing else is downloaded."""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import numpy as np
from scipy.io import wavfile

from ...language.phonemes import pronounce

DEFAULT_ROOT = os.environ.get("LJSPEECH_DIR", "/workspace/speech-data/lj/LJSpeech-1.1")
SR = 22050


@dataclass
class Clip:
    id: str
    text: str
    audio: np.ndarray       # float32 mono, SR
    sr: int = SR

    @property
    def heldout(self) -> bool:
        return is_heldout(self.id)


def is_heldout(clip_id: str) -> bool:
    return int(hashlib.sha1(clip_id.encode()).hexdigest(), 16) % 10 == 0


def available(root: Optional[str] = None) -> bool:
    r = Path(root or DEFAULT_ROOT)
    return (r / "metadata.csv").exists() and (r / "wavs").exists() and any((r / "wavs").iterdir())


def _all_in_cmudict(text: str) -> bool:
    import re
    ws = re.findall(r"[A-Za-z']+", text)
    return bool(ws) and all(pronounce(w).source == "cmudict" for w in ws)


def list_clips(root: Optional[str] = None, min_s=1.5, max_s=9.0) -> List[tuple]:
    r = Path(root or DEFAULT_ROOT)
    out = []
    for line in open(r / "metadata.csv", encoding="utf-8"):
        parts = line.rstrip("\n").split("|")
        if len(parts) < 3:
            continue
        cid, text = parts[0], parts[2]
        p = r / "wavs" / f"{cid}.wav"
        if not p.exists():
            continue
        if any(ch.isdigit() for ch in text) or not _all_in_cmudict(text):
            continue
        out.append((cid, text, p))
    return out


def load_clip(cid: str, text: str, path: Path) -> Optional[Clip]:
    try:
        sr, x = wavfile.read(path)
    except Exception:
        return None
    if sr != SR or x.dtype != np.int16:
        return None
    return Clip(cid, text, x.astype(np.float32) / 32768.0, sr)


def iter_clips(root: Optional[str] = None, limit: Optional[int] = None, max_s: float = 9.0):
    n = 0
    for cid, text, p in list_clips(root):
        c = load_clip(cid, text, p)
        if c is None or not 1.5 <= len(c.audio) / c.sr <= max_s:
            continue
        yield c
        n += 1
        if limit and n >= limit:
            return
