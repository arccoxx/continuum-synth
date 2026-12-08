"""Residual error-inversion fitting (Path B).

Mirrors the loop of arccoxx/pure-symbolic-lm (``pslm/selfsup``: signed residual per position; an adjustment is kept only when
the total residual strictly decreases; halt on ``fixed_point`` or ``budget_exhausted``), adapted from discrete count
tables to continuous targets:

    prediction  = symbolic prior (Path A formant render, DTW-aligned)  +  sum of group corrections theta_g
    residual    = target (real LJSpeech frame)  -  prediction
    inversion   : for each group g, delta_g = (W_g^T r) / (diag(W_g^T W_g) + lambda_g)   (ridge-shrunk model inverse)
    acceptance  : theta_g += eta * delta_g is accepted only if the weighted SSE strictly decreases
                  (eta halves up to 6 times; a group that cannot decrease the residual is rejected)
    halt        : 'fixed_point' when a full sweep improves the residual by < tol (relative), else 'budget_exhausted'

Differences from PSL (stated honestly): the corrections are float parameters (PSL has zero learned floats), the residual is a
weighted squared cepstral distance rather than an integer miss count, and groups are shrunk toward zero (ridge)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp

from ...language.phonemes import PHONEMES, VOWEL_SET
from ..schema import SIL

PHONES = [SIL] + sorted(PHONEMES)
PIDX = {p: i for i, p in enumerate(PHONES)}
NP = len(PHONES)
CLASSES = ["sil", "vow_front", "vow_back", "stop", "fric", "affr", "nasal", "liquid", "glide"]
NC = len(CLASSES)
_FRONT = {"IY", "IH", "EY", "EH", "AE"}


def phone_class(sym: str) -> int:
    if sym == SIL:
        return 0
    if sym in VOWEL_SET:
        return 1 if sym in _FRONT else 2
    m = PHONEMES[sym][1]
    return {"stop": 3, "fricative": 4, "affricate": 5, "nasal": 6, "liquid": 7, "glide": 8}[m]


CENTRES = np.array([0.1, 0.5, 0.9])


def state_weights(rel: np.ndarray) -> np.ndarray:
    """Linear hat basis over the three states (sums to 1)."""
    r = np.clip(rel, CENTRES[0], CENTRES[-1])
    w = np.maximum(0.0, 1.0 - np.abs(r[:, None] - CENTRES[None, :]) / 0.4)
    return w / w.sum(1, keepdims=True)


def left_w(rel):
    return np.maximum(0.0, 1.0 - 2.0 * rel)


def right_w(rel):
    return np.maximum(0.0, 2.0 * rel - 1.0)


@dataclass
class FitLog:
    group_names: List[str]
    sse_per_sweep: List[float]
    heldout_per_sweep: List[float]
    accepted: List[dict] = field(default_factory=list)
    rejected: int = 0
    halt: str = ""
    sweeps: int = 0


def build_designs(ph, rel, lcls, rcls) -> Dict[str, sp.csr_matrix]:
    n = len(ph)
    rows = np.arange(n)
    sw = state_weights(rel)
    D = {}
    D["bias"] = sp.csr_matrix((np.ones(n), (rows, np.zeros(n, dtype=int))), shape=(n, 1))
    r3 = np.repeat(rows, 3); c3 = (ph[:, None] * 3 + np.arange(3)[None, :]).ravel()
    D["phone_state"] = sp.csr_matrix((sw.ravel(), (r3, c3)), shape=(n, NP * 3))
    D["left_ctx"] = sp.csr_matrix((left_w(rel), (rows, ph * NC + lcls)), shape=(n, NP * NC))
    D["right_ctx"] = sp.csr_matrix((right_w(rel), (rows, ph * NC + rcls)), shape=(n, NP * NC))
    return D


LAMBDAS = {"bias": 1.0, "phone_state": 5.0, "left_ctx": 40.0, "right_ctx": 40.0}


def apply_theta(designs, theta, dim) -> np.ndarray:
    out = np.zeros((designs["bias"].shape[0], dim))
    for g, W in designs.items():
        out += W @ theta[g]
    return out


def fit_inversion(R, P, designs, wvec, lambdas=LAMBDAS, budget=40, tol=2e-4, heldout=None, order=None,
                  verbose=False) -> Tuple[Dict[str, np.ndarray], FitLog]:
    """R, P: [n, dim] target and prior.  designs: dict of sparse [n, G].  wvec: [dim] metric weights.
    heldout: optional (R_h, P_h, designs_h) monitored only (never fitted)."""
    dim = R.shape[1]
    order = order or list(designs)
    theta = {g: np.zeros((W.shape[1], dim)) for g, W in designs.items()}
    diag = {g: np.asarray(W.multiply(W).sum(0)).ravel() for g, W in designs.items()}
    pred = P.astype(np.float64).copy()

    def sse(p):
        d = R - p
        return float(np.sum(wvec * d * d) / len(R))

    def held():
        if heldout is None:
            return float("nan")
        Rh, Ph, Dh = heldout
        d = Rh - (Ph + apply_theta(Dh, theta, dim))
        return float(np.sum(wvec * d * d) / len(Rh))

    cur = sse(pred)
    log = FitLog(order, [cur], [held()])
    for sweep in range(budget):
        start = cur
        for g in order:
            r = R - pred
            delta = (designs[g].T @ r) / (diag[g] + lambdas[g])[:, None]
            eta, ok = 1.0, False
            for _ in range(6):
                cand = pred + eta * (designs[g] @ delta)
                s = sse(cand)
                if s < cur:
                    ok = True
                    break
                eta *= 0.5
            if ok:
                theta[g] += eta * delta
                pred = cand
                log.accepted.append({"sweep": sweep, "group": g, "eta": eta, "sse": s})
                cur = s
            else:
                log.rejected += 1
        log.sse_per_sweep.append(cur)
        log.heldout_per_sweep.append(held())
        log.sweeps = sweep + 1
        if verbose:
            print(f"sweep {sweep:2d} sse {cur:.5f} heldout {log.heldout_per_sweep[-1]:.5f}", flush=True)
        if (start - cur) <= tol * start:
            log.halt = "fixed_point"
            break
    else:
        log.halt = "budget_exhausted"
    return theta, log


def metric_weights(dim: int) -> np.ndarray:
    w = np.full(dim, 2.0)
    w[0] = 1.0
    return w * (20.0 / np.log(10.0)) ** 2        # SSE == mean squared log-spectral distance in dB^2


def lsd_from_sse(sse_val: float) -> float:
    return float(np.sqrt(sse_val))
