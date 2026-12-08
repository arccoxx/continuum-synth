"""LPC-cepstral source-filter vocoder (numpy only; WORLD/pyworld could not be built on the box - no C++ compiler).

frames of real cepstra (c0 = log gain, c1.. = envelope) + f0 + voicing strength -> minimum-phase filter per frame
(homomorphic folding) applied by overlap-add (Hann, 50 % overlap) to a unit-power excitation:
pulse train (voiced, sqrt(voicing)) mixed with white noise (sqrt(1-voicing))."""
from __future__ import annotations

import numpy as np

from ..analysis import NFFT
from .align import HOP


def min_phase_spectra(C: np.ndarray, nfft: int = NFFT) -> np.ndarray:
    C = np.asarray(C, dtype=np.float64)
    T, dim = C.shape
    fold = np.zeros((T, nfft))
    fold[:, 0] = C[:, 0]
    fold[:, 1:dim] = 2.0 * C[:, 1:]
    return np.exp(np.fft.fft(fold, axis=1)[:, :nfft // 2 + 1])      # H(w) of a minimum-phase filter


def excitation(f0: np.ndarray, voicing: np.ndarray, n: int, sr: int, hop: int = HOP, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    tf = np.arange(len(f0)) * hop
    f0s = np.interp(t, tf, np.where(f0 > 0, f0, 120.0))
    v = np.clip(np.interp(t, tf, voicing), 0, 1)
    ph = np.cumsum(f0s) / sr
    k = np.floor(ph)
    pulse = np.zeros(n)
    edge = np.flatnonzero(np.diff(np.concatenate([[k[0] - 1], k])) > 0)
    pulse[edge] = 1.0
    pulses = pulse * np.sqrt(sr / f0s)                              # unit mean power
    noise = rng.standard_normal(n)
    return np.sqrt(v) * pulses + np.sqrt(1 - v) * noise


def render(C, f0, voicing, sr: int = 22050, hop: int = HOP, seed: int = 0, nfft: int = 1024) -> np.ndarray:
    T = len(C)
    n = (T - 1) * hop + 1
    e = excitation(f0, voicing, n + 2 * hop, sr, hop, seed)
    H = min_phase_spectra(C, nfft)
    win = np.hanning(2 * hop + 1)[:2 * hop]       # periodic-ish Hann, 50 % overlap sums to ~1
    out = np.zeros(n + 2 * nfft)
    for m in range(T):
        a = m * hop - hop
        seg = np.zeros(2 * hop)
        lo, hi = max(a, 0), min(a + 2 * hop, len(e))
        if hi > lo:
            seg[lo - a:hi - a] = e[lo:hi]
        y = np.fft.irfft(np.fft.rfft(seg * win, nfft) * H[m], nfft)
        s = max(a, 0)
        off = s - a
        out[s:s + nfft - off] += y[off:]
    out = out[:n]
    return out / max(1e-9, np.max(np.abs(out))) * 0.9
