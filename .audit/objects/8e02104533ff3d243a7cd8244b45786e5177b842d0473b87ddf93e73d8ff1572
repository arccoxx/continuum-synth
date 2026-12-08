"""Klatt-style cascade/parallel formant synthesizer driven by planner tracks.

source:  glottal-derivative pulse train (Rosenberg-C flow, differentiated) with jitter/shimmer + breathy
         aspiration, plus white noise for the parallel branch.
cascade: nasal pole/zero blend -> F1..F5 digital resonators (voicing + aspiration)
parallel: three resonators with per-frame (freq, bw, amp) for frication and stop bursts (high-passed noise).
Resonator coefficients are updated every 2.5 ms; filter state is carried across frames (scipy.signal.lfilter zi)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List

import numpy as np
from scipy.signal import lfilter

from ..duration import assign_durations
from ..prosody import f0_contour
from ..schema import Utterance
from . import table as T
from .planner import build_units, rasterize


@dataclass
class Voice:
    f0_mean: float = 150.0
    declination: float = 0.25
    accent: float = 0.14
    final_fall: float = 0.12
    formant_scale: float = 1.0
    rate: float = 0.9
    open_quotient: float = 0.55
    tilt: float = 0.8           # radiation/tilt compensation: y[n]-tilt*y[n-1] on the cascade branch
    breathiness: float = 1.0
    seed: int = 7
    noise_floor_db: float = -32.0   # background noise relative to stressed-vowel RMS (digital silence is unnatural)


@dataclass
class SpeechResult:
    audio: np.ndarray
    sample_rate: int
    segments: List[dict]            # {'index','symbol','stress','word_index','onset','duration'}
    tracks: dict = field(default_factory=dict)
    utterance: Utterance = None

    @property
    def duration_s(self):
        return len(self.audio) / self.sample_rate


def _res(f, bw, sr):
    f = np.minimum(f, 0.48 * sr)
    C = -np.exp(-2 * np.pi * bw / sr)
    B = 2 * np.exp(-np.pi * bw / sr) * np.cos(2 * np.pi * f / sr)
    return 1 - B - C, B, C


def _bandpass(f, bw, sr):
    """Resonator with a zero at DC/Nyquist, scaled to unit gain at its centre frequency."""
    f = min(float(f), 0.48 * sr)
    C = -np.exp(-2 * np.pi * bw / sr)
    B = 2 * np.exp(-np.pi * bw / sr) * np.cos(2 * np.pi * f / sr)
    w = 2 * np.pi * f / sr
    den = abs(1 - B * np.exp(-1j * w) - C * np.exp(-2j * w))
    g = den / abs(1 - np.exp(-2j * w))
    return g, B, C


def glottal_derivative(f0, sr, oq=0.55, rng=None, jitter=0.004):
    """Differentiated Rosenberg-C glottal flow for a per-sample f0 array (>0)."""
    n = len(f0)
    if rng is not None and jitter:
        f0 = f0 * (1 + jitter * rng.standard_normal(n // 200 + 2).repeat(200)[:n])
    ph = np.cumsum(f0) / sr
    p = ph - np.floor(ph)
    tp, tn = 0.7 * oq, 0.3 * oq
    flow = np.where(p < tp, 0.5 * (1 - np.cos(np.pi * p / tp)),
                    np.where(p < tp + tn, np.cos(0.5 * np.pi * (p - tp) / tn), 0.0))
    d = np.diff(flow, prepend=flow[0]) * (sr / np.maximum(f0, 1.0)) / 4.0  # normalise peak ~ O(1)
    return d, ph


def synthesize(utt: Utterance, voice: Voice = None, hop_ms=None) -> SpeechResult:
    voice = voice or Voice()
    utt = utt.validate()
    ut = assign_durations(utt, rate=voice.rate)
    sr = ut.sample_rate
    total = ut.total_samples
    units = build_units(ut, voice.formant_scale)
    tr = rasterize(units, total, sr, voice.formant_scale)
    hop, tc = tr["hop"], tr["tc"]
    rng = np.random.default_rng(voice.seed)
    t = np.arange(total, dtype=np.float64)

    def per_sample(v):
        return np.interp(t, tc, v)

    f0 = f0_contour(ut, t, voice.f0_mean, voice.declination, voice.accent, voice.final_fall)
    d, ph = glottal_derivative(f0, sr, voice.open_quotient, rng)
    av = per_sample(tr["av"]); ah = per_sample(tr["ah"]); af = per_sample(tr["af"])
    shimmer = 1 + 0.02 * rng.standard_normal(total // 400 + 2).repeat(400)[:total]
    noise_h = rng.standard_normal(total)
    noise_f = rng.standard_normal(total)
    # voiced frication modulation: noise amplitude follows the glottal cycle
    p = ph - np.floor(ph)
    gl_mod = np.where(per_sample(tr["mod"].astype(float)) > 0.5, 0.35 + 0.65 * (0.5 - 0.5 * np.cos(2 * np.pi * p)), 1.0)
    src_c = 3.0 * av * shimmer * d + 0.12 * voice.breathiness * ah * noise_h
    src_p = 0.5 * af * gl_mod * noise_f

    nf = len(tc)
    out = np.zeros(total)
    zi_c = [np.zeros(2) for _ in range(5)]
    zi_np = np.zeros(2); zi_nz = np.zeros(2); zi_tilt = np.zeros(1)
    zi_p = [np.zeros(2) for _ in range(3)]
    F, B, Nc, Nz, FR = tr["F"], tr["B"], tr["nasal"], tr["nzero"], tr["fric"]
    starts = np.maximum(0, (tc - hop // 2).astype(int))
    for k in range(nf):
        a = starts[k]
        b = starts[k + 1] if k + 1 < nf else total
        if a >= total or b <= a:
            continue
        x = src_c[a:b]
        nc = Nc[k]
        if nc > 0.01:
            A, Bc, C = _res(np.array(T.NASAL_POLE), T.NASAL_POLE_BW, sr)
            y, zi_np = lfilter([A], [1, -Bc, -C], x, zi=zi_np)
            # antiresonator (unity DC gain)
            Ar, Br, Cr = _res(np.array(Nz[k]), T.NASAL_ZERO_BW, sr)
            y, zi_nz = lfilter([1 / Ar, -Br / Ar, -Cr / Ar], [1], y, zi=zi_nz)
            x = (1 - nc) * x + nc * y
        else:
            zi_np *= 0.0; zi_nz *= 0.0
        freqs = [F[k, 0], F[k, 1], F[k, 2], T.F4 * voice.formant_scale, T.F5 * voice.formant_scale]
        bws = [B[k, 0], B[k, 1], B[k, 2], T.BW4, T.BW5]
        for j in range(5):
            A, Bc, C = _res(np.array(freqs[j]), bws[j], sr)
            x, zi_c[j] = lfilter([A], [1, -Bc, -C], x, zi=zi_c[j])
        y, zi_tilt = lfilter([1.0, -voice.tilt], [1.0], x, zi=zi_tilt)
        s = src_p[a:b]
        if np.any(FR[k, :, 2] > 0) or np.any(np.abs(zi_p[0]) > 1e-9):
            for j in range(3):
                fj, bj, aj = FR[k, j]
                if aj <= 0:
                    continue
                g, Bc, C = _bandpass(fj, bj, sr)
                yy, zi_p[j] = lfilter([g, 0.0, -g], [1, -Bc, -C], s, zi=zi_p[j])
                y = y + aj * yy
        out[a:b] = y
    if voice.noise_floor_db is not None:
        vm = np.zeros(total, dtype=bool)
        for e in ut.events:
            if e.is_vowel and e.stress == 1:
                vm[e.onset:e.onset + e.duration] = True
        ref = np.sqrt(np.mean(out[vm] ** 2)) if vm.any() else np.sqrt(np.mean(out ** 2))
        nz = lfilter([1.0], [1.0, -0.6], rng.standard_normal(total))
        out = out + nz / np.std(nz) * ref * 10 ** (voice.noise_floor_db / 20.0)
    # gentle normalisation: peak 0.9
    peak = np.max(np.abs(out)) + 1e-12
    out = out * (0.9 / peak)
    segs = [dict(index=i, symbol=e.symbol, stress=e.stress, word_index=e.word_index, onset=e.onset, duration=e.duration)
            for i, e in enumerate(ut.events)]
    return SpeechResult(out, sr, segs, dict(tr, f0=f0), ut)
