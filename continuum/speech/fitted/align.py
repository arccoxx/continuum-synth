"""Phoneme alignment without a forced aligner: CMUdict + duration-model prior (Path A render) + DTW.

1. trim leading/trailing silence of the real clip;
2. render the text with Path A (LJ-matched voice, no lead/tail silence);
3. DTW the two LPC-cepstral frame sequences (cepstral-mean normalised, plus log-energy and voicing terms) with
   slope-constrained steps (1,1),(1,2),(2,1) (vectorised per row);
4. read off, for each real frame, the Path A frame it matches and therefore its phoneme / relative position."""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from ..analysis import autocorr_pitch, lpc_cepstra, voicing_flags
from ..formant import SpeechResult, Voice, synthesize
from ..intake import from_text
from ..schema import SIL

SR = 22050
HOP = int(round(0.005 * SR))
LJ_VOICE = Voice(f0_mean=185.0, formant_scale=1.15, declination=0.2, accent=0.12, rate=1.0, tilt=0.8)


def trim_silence(x: np.ndarray, sr: int = SR, db: float = -42.0, margin_s: float = 0.04) -> np.ndarray:
    win = int(0.01 * sr)
    n = len(x) // win
    e = 20 * np.log10(np.sqrt(np.mean(x[:n * win].reshape(n, win) ** 2, 1)) + 1e-9)
    idx = np.flatnonzero(e > e.max() + db)
    a = max(0, idx[0] * win - int(margin_s * sr))
    b = min(len(x), (idx[-1] + 1) * win + int(margin_s * sr))
    return x[a:b]


@dataclass
class Features:
    cep: np.ndarray        # [T, 32]
    f0: np.ndarray         # [T]
    per: np.ndarray        # [T] periodicity 0..1
    voiced: np.ndarray     # [T] bool
    rms: np.ndarray        # [T]


def features(x: np.ndarray, sr: int = SR) -> Features:
    cep, _ = lpc_cepstra(x, sr, HOP)
    voiced, f0, per, rms = voicing_flags(x, sr, HOP)
    T = min(len(cep), len(f0))
    return Features(cep[:T], f0[:T], per[:T], voiced[:T], rms[:T])


def dtw_features(F: Features, ncep: int = 13) -> np.ndarray:
    c = F.cep[:, 1:ncep].copy()
    c -= c.mean(0, keepdims=True)
    c0 = F.cep[:, 0] - np.median(F.cep[:, 0])
    return np.concatenate([c, 0.25 * c0[:, None], 0.8 * F.voiced[:, None].astype(float)], axis=1)


def dtw_path(A: np.ndarray, B: np.ndarray):
    """Align rows of A (n) to rows of B (m): monotone path from (0,0) to (n-1,m-1).  Returns int array [K,2]."""
    n, m = len(A), len(B)
    cost = ((A[:, None, :] - B[None, :, :]) ** 2).sum(-1)
    INF = 1e18
    D = np.full((n, m), INF)
    ch = np.zeros((n, m), dtype=np.int8)
    D[0, 0] = cost[0, 0]
    pen = 0.3 * np.median(cost)
    for i in range(1, n):
        cand = np.full((3, m), INF)
        cand[0, 1:] = D[i - 1, :-1]                       # (1,1)
        cand[1, 2:] = D[i - 1, :-2] + pen                 # (1,2)
        if i >= 2:
            cand[2, 1:] = D[i - 2, :-1] + pen             # (2,1)
        k = np.argmin(cand, 0)
        D[i] = cost[i] + cand[k, np.arange(m)]
        ch[i] = k
    i, j = n - 1, m - 1
    path = [(i, j)]
    while (i, j) != (0, 0):
        k = ch[i, j]
        di, dj = [(1, 1), (1, 2), (2, 1)][k]
        i, j = i - di, j - dj
        if i < 0 or j < 0:
            break
        path.append((i, j))
    return np.array(path[::-1])


@dataclass
class Alignment:
    text: str
    seg_index: np.ndarray       # [T_real] phoneme (event) index in the Path A utterance
    rel_pos: np.ndarray         # [T_real] 0..1 position inside the segment (in Path A time)
    synth_frame: np.ndarray     # [T_real] matched Path A frame (float)
    result: SpeechResult
    real: Features
    prior: Features
    real_dur: np.ndarray        # [n_events] aligned real duration (samples)
    prior_dur: np.ndarray       # [n_events] Path A duration (samples)
    cost: float


def prior_render(text: str, voice: Voice = LJ_VOICE, sr: int = SR, scale=None, lead_ms=0, tail_ms=0) -> SpeechResult:
    utt = from_text(text, sr, lead_ms=lead_ms, tail_ms=tail_ms)
    return synthesize(utt, voice)


def seg_of_frames(result: SpeechResult, n_frames: int, hop: int = HOP):
    """For synth analysis frames k (centred at k*hop): event index and relative position."""
    segs = result.segments
    on = np.array([s["onset"] for s in segs]); du = np.array([s["duration"] for s in segs])
    t = np.minimum(np.arange(n_frames) * hop, on[-1] + du[-1] - 1)
    idx = np.clip(np.searchsorted(on, t, side="right") - 1, 0, len(segs) - 1)
    rel = np.clip((t - on[idx]) / np.maximum(1, du[idx]), 0, 0.9999)
    return idx, rel


def align_clip(text: str, audio: np.ndarray, voice: Voice = LJ_VOICE, sr: int = SR) -> Alignment:
    real_audio = trim_silence(audio, sr)
    res = prior_render(text, voice, sr)
    Fr = features(real_audio, sr)
    Fp = features(res.audio, sr)
    A, B = dtw_features(Fp), dtw_features(Fr)
    path = dtw_path(A, B)
    # for each real frame, matched synth frame (mean over path points hitting it)
    sf = np.interp(np.arange(len(B)), path[:, 1], path[:, 0])
    seg_s, rel_s = seg_of_frames(res, len(A))
    j = np.clip(np.round(sf).astype(int), 0, len(A) - 1)
    seg = seg_s[j]
    # relative position within the segment measured in synth time, continuous
    on = np.array([s["onset"] for s in res.segments]); du = np.array([s["duration"] for s in res.segments])
    tsyn = sf * HOP
    rel = np.clip((tsyn - on[seg]) / np.maximum(1, du[seg]), 0, 0.9999)
    n_ev = len(res.segments)
    real_dur = np.bincount(seg, minlength=n_ev) * HOP
    cost = float(np.mean(np.sum((A[path[:, 0]] - B[path[:, 1]]) ** 2, 1)))
    return Alignment(text, seg, rel, sf, res, Fr, Fp, real_dur.astype(float), du.astype(float), cost)
