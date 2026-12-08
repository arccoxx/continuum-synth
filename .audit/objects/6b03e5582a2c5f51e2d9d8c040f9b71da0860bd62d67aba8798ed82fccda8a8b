"""Measurement tools shared by the tests and the fitted path (numpy/scipy only):
frame LPC formants, F0 + voicing, LPC-cepstra, RMS/level, spectral distance."""
from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.linalg import solve_toeplitz

HOP_S = 0.005
WIN_S = 0.025
CEP_DIM = 32
LPC_ORDER = 24
NFFT = 1024


def preemph(x, a=0.97):
    x = np.asarray(x, dtype=np.float64)
    return np.append(x[:1], x[1:] - a * x[:-1])


def frame_signal(x, win, hop, center=True):
    x = np.asarray(x, dtype=np.float64)
    if center:
        x = np.pad(x, (win // 2, win // 2))
    n = 1 + max(0, (len(x) - win)) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return x[idx]


def n_frames(n_samples: int, hop: int) -> int:
    return 1 + n_samples // hop


def lpc_from_autocorr(r, order):
    r = np.asarray(r, dtype=np.float64).copy()
    r[0] = r[0] * 1.0001 + 1e-9
    a = solve_toeplitz(r[:order], r[1:order + 1])
    err = r[0] - a @ r[1:order + 1]
    return a, max(err, 1e-12)


def lpc_formants(segment, sr, order=None, fmax=5500.0, n_formants=4):
    """Formant estimates (Hz, bandwidths) for one steady segment (>= ~25 ms)."""
    x = preemph(np.asarray(segment, dtype=np.float64)) * np.hanning(len(segment))
    order = order or int(2 + sr / 1000)
    r = np.correlate(x, x, "full")[len(x) - 1:len(x) + order]
    a, _ = lpc_from_autocorr(r, order)
    roots = np.roots(np.concatenate([[1.0], -a]))
    roots = roots[np.imag(roots) > 0.01]
    f = np.angle(roots) * sr / (2 * np.pi)
    bw = -np.log(np.abs(roots)) * sr / np.pi
    ok = (f > 150) & (f < fmax) & (bw < 450)
    f, bw = f[ok], bw[ok]
    o = np.argsort(f)
    return f[o][:n_formants], bw[o][:n_formants]


def autocorr_pitch(x, sr, hop=int(0.005 * 22050), fmin=70.0, fmax=400.0, win_s=0.04):
    """Frame-wise (f0, periodicity in [0,1], rms) via normalised autocorrelation with parabolic refinement.
    Returns arrays per frame at `hop` samples."""
    x = np.asarray(x, dtype=np.float64)
    win = int(win_s * sr)
    fr = frame_signal(x, win, hop)
    fr = fr - fr.mean(1, keepdims=True)
    w = np.hanning(win)
    fr = fr * w
    nfft = 1 << int(np.ceil(np.log2(2 * win)))
    F = np.fft.rfft(fr, nfft, axis=1)
    ac = np.fft.irfft(np.abs(F) ** 2, nfft, axis=1)[:, :win]
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2, nfft)[:win]
    ac = ac / (ac[:, :1] + 1e-12)
    ac = ac / (wac / wac[0] + 1e-12)[None, :]
    lo, hi = int(sr / fmax), int(sr / fmin)
    seg = ac[:, lo:hi]
    k = np.argmax(seg, axis=1)
    peak = seg[np.arange(len(seg)), k]
    lag = (k + lo).astype(np.float64)
    ii = np.clip(k + lo, 1, win - 2)
    y0, y1, y2 = ac[np.arange(len(ac)), ii - 1], ac[np.arange(len(ac)), ii], ac[np.arange(len(ac)), ii + 1]
    den = y0 - 2 * y1 + y2
    shift = np.where(np.abs(den) > 1e-9, 0.5 * (y0 - y2) / den, 0.0)
    f0 = sr / (lag + np.clip(shift, -1, 1))
    rms = np.sqrt(np.mean(fr ** 2, 1) / np.mean(w ** 2))
    return f0, np.clip(peak, 0, 1), rms


def voicing_flags(x, sr, hop, thresh=0.45, floor_db=-45.0):
    f0, per, rms = autocorr_pitch(x, sr, hop)
    peak = np.max(rms) + 1e-12
    voiced = (per > thresh) & (20 * np.log10(rms / peak + 1e-12) > floor_db)
    return voiced, f0, per, rms


def lpc_cepstra(x, sr, hop=None, order=LPC_ORDER, dim=CEP_DIM, win_s=WIN_S):
    """Per-frame real cepstrum of the LPC log-spectrum (c0 = log of per-sample residual power^0.5 incl. envelope mean).
    Returns (C [frames, dim], log_energy [frames])."""
    hop = hop or int(round(HOP_S * sr))
    win = int(round(win_s * sr))
    fr = frame_signal(preemph(x), win, hop) * np.hanning(win)
    wpow = np.sum(np.hanning(win) ** 2)
    n = fr.shape[0]
    ac = np.fft.irfft(np.abs(np.fft.rfft(fr, 2048, axis=1)) ** 2, 2048, axis=1)[:, :order + 1] / wpow
    A = np.zeros((n, NFFT // 2 + 1), dtype=np.complex128)
    G = np.zeros(n)
    for i in range(n):
        r = ac[i]
        if r[0] < 1e-10:
            a, g = np.zeros(order), 1e-10
            G[i] = 1e-10
            A[i] = 1.0
            continue
        a, g = lpc_from_autocorr(r, order)
        G[i] = g
        A[i] = np.fft.rfft(np.concatenate([[1.0], -a]), NFFT)
    logmag = 0.5 * np.log(G)[:, None] - np.log(np.abs(A) + 1e-12)
    cep = np.fft.irfft(logmag, NFFT, axis=1)[:, :dim]
    return cep, 0.5 * np.log(G)


def log_spectrum_from_cep(C, nfft=NFFT):
    """Inverse of the above (log magnitude, nfft//2+1 bins) from cepstra [frames, dim]."""
    C = np.atleast_2d(C)
    dim = C.shape[1]
    full = np.zeros((C.shape[0], nfft))
    full[:, :dim] = C
    full[:, nfft - dim + 1:] = C[:, :0:-1][:, :dim - 1]
    return np.real(np.fft.rfft(full, axis=1))


def lsd_db(C1, C2):
    """Log-spectral distance (dB) between cepstral frames (including c0 / level)."""
    d = np.asarray(C1) - np.asarray(C2)
    # log|H| difference: c0 + 2*sum c_n cos -> mean-square over frequency = d0^2 + 2*sum d_n^2
    msq = d[:, 0] ** 2 + 2 * np.sum(d[:, 1:] ** 2, axis=1)
    return (20.0 / np.log(10.0)) * np.sqrt(msq)


def rms_db(x):
    x = np.asarray(x, dtype=np.float64)
    return 20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12) if x.size else -240.0
