"""Path B renderer: Path-A symbolic prior + fitted corrections -> LPC-cepstral vocoder."""
from __future__ import annotations

from typing import Union

import numpy as np

from ..duration import assign_durations
from ..formant import SpeechResult, Voice, synthesize
from ..intake import from_text
from ..schema import Utterance
from . import vocoder
from .align import HOP, LJ_VOICE, SR, features, seg_of_frames
from .fit import NC, PIDX, apply_theta, build_designs, phone_class
from .extract import N_STRESS
from .model import FittedModel


def frame_labels(res: SpeechResult, T: int):
    idx, rel = seg_of_frames(res, T)
    segs = res.segments
    ph = np.array([PIDX[s["symbol"]] for s in segs])
    cls = np.array([phone_class(s["symbol"]) for s in segs])
    left = np.concatenate([[0], cls[:-1]])
    right = np.concatenate([cls[1:], [0]])
    st = np.array([N_STRESS[s["stress"]] for s in segs])
    return ph[idx], rel, left[idx], right[idx], st[idx], idx


def f0_features(pos, st, ph):
    n = len(pos)
    import scipy.sparse as sp
    rows = np.arange(n)
    D = {"bias": sp.csr_matrix((np.ones(n), (rows, np.zeros(n, int))), shape=(n, 1)),
         "slope": sp.csr_matrix((pos - 0.5, (rows, np.zeros(n, int))), shape=(n, 1)),
         "final": sp.csr_matrix(((pos > 0.85).astype(float), (rows, np.zeros(n, int))), shape=(n, 1)),
         "phone": sp.csr_matrix((np.ones(n), (rows, ph)), shape=(n, len(PIDX)))}
    m1, m2 = (st == 1), (st == 2)
    D["stress"] = sp.csr_matrix((np.concatenate([m1, m2]).astype(float),
                                 (np.concatenate([rows, rows]), np.concatenate([np.zeros(n, int), np.ones(n, int)]))), shape=(n, 2))
    return D


# n_corr=12: only the low-order cepstral corrections (level, tilt, broad shape) are applied by default; the prior's
# formant detail (higher quefrencies) is kept.  Full-order (32) corrections lower held-out LSD further but blur formants
# and gave worse ASR intelligibility (see docs/speech-rendering-comparison.md).
def predict_frames(model: FittedModel, res: SpeechResult, prior_feats=None, strength: float = 1.0, n_corr: int = 12):
    F = prior_feats or features(res.audio, res.sample_rate)
    T = len(F.cep)
    ph, rel, lc, rc, st, idx = frame_labels(res, T)
    D = build_designs(ph, rel, lc, rc)
    corr = apply_theta(D, model.cep, F.cep.shape[1]) * strength
    corr[:, n_corr:] = 0.0
    cep = F.cep + corr
    vprior = np.where(F.voiced, np.clip(F.per, 0.3, 1.0), 0.0)
    v = np.clip(vprior + apply_theta(D, model.voicing, 1)[:, 0], 0, 1)
    f0t = res.tracks["f0"]
    lf = np.log(f0t[np.minimum(np.arange(T) * HOP, len(f0t) - 1)])
    pos = np.arange(T) / max(1, T - 1)
    Df = f0_features(pos, st, ph)
    lf = lf + apply_theta(Df, model.f0, 1)[:, 0]
    return cep, v, np.exp(lf), dict(prior_cep=F.cep, ph=ph, rel=rel, idx=idx, vprior=vprior)


def synthesize_fitted(text_or_utt: Union[str, Utterance], model: FittedModel = None, voice: Voice = LJ_VOICE,
                      seed: int = 0, sample_rate: int = SR, strength: float = 1.0, n_corr: int = 12) -> SpeechResult:
    model = model or FittedModel.load()
    utt = from_text(text_or_utt, sample_rate) if isinstance(text_or_utt, str) else text_or_utt
    ut = assign_durations(utt.validate(), rate=voice.rate, scale=model.duration_scale)
    res = synthesize(ut, voice)                                  # symbolic prior (Path A, LJ-matched voice)
    cep, v, f0, info = predict_frames(model, res, None, strength, n_corr)
    y = vocoder.render(cep, f0, v, sample_rate, HOP, seed)
    n = ut.total_samples
    y = np.pad(y, (0, max(0, n - len(y))))[:n]
    return SpeechResult(y, sample_rate, res.segments, dict(res.tracks, cep=cep, voicing=v, f0_fit=f0), ut)
