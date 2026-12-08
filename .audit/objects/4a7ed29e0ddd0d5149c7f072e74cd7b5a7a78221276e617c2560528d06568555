"""F0 contour: declination + stress accents + phrase-final fall, optional per-event anchors."""
from __future__ import annotations

import numpy as np

from .schema import SIL, Utterance


def accent_shape(utt_timed: Utterance):
    """Return list of (centre_sample, width_samples, weight) for stressed vowels."""
    out = []
    for e in utt_timed.events:
        if e.is_vowel and e.stress in (1, 2):
            out.append((e.onset + e.duration / 2.0, 0.6 * e.duration + 800, 1.0 if e.stress == 1 else 0.5))
    return out


def f0_contour(utt_timed: Utterance, t, f0_mean=120.0, declination=0.25, accent=0.14, final_fall=0.12):
    """Per-sample (or per-frame) f0 for time array ``t`` (samples)."""
    t = np.asarray(t, dtype=np.float64)
    ev = utt_timed.events
    speech = [e for e in ev if e.symbol != SIL]
    t0 = speech[0].onset
    t1 = speech[-1].onset + speech[-1].duration
    u = np.clip((t - t0) / max(1, t1 - t0), 0, 1)
    f = f0_mean * (1.0 + declination * (0.5 - u))
    for c, w, a in accent_shape(utt_timed):
        f = f + f0_mean * accent * a * np.exp(-0.5 * ((t - c) / w) ** 2)
    last_v = [e for e in speech if e.is_vowel]
    if last_v:
        lv = last_v[-1]
        d = np.clip((t - lv.onset) / max(1, lv.duration), 0, 1)
        f = f * (1.0 - final_fall * d * (t >= lv.onset))
    anchors = [(e.onset + e.duration / 2.0, e.f0_hz) for e in ev if e.f0_hz]
    if anchors:
        at = np.array([a for a, _ in anchors])
        base = np.interp(at, t, f) if len(t) > 1 else np.full(len(at), f[0])
        ratio = np.array([v for _, v in anchors]) / base
        f = f * np.interp(t, at, ratio)
    return f
