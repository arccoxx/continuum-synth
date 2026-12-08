"""Turn aligned clips into flat training frames (cached as npz)."""
from __future__ import annotations

import numpy as np

from ..schema import SIL
from .align import HOP, Alignment, align_clip
from .fit import PIDX, phone_class

N_STRESS = {None: -1, 0: 0, 1: 1, 2: 2}


def extract(text: str, audio: np.ndarray):
    a: Alignment = align_clip(text, audio)
    segs = a.result.segments
    T = len(a.seg_index)
    n_ev = len(segs)
    ph_e = np.array([PIDX[s["symbol"]] for s in segs], dtype=np.int16)
    cls_e = np.array([phone_class(s["symbol"]) for s in segs], dtype=np.int8)
    left_e = np.concatenate([[0], cls_e[:-1]]).astype(np.int8)
    right_e = np.concatenate([cls_e[1:], [0]]).astype(np.int8)
    st_e = np.array([N_STRESS[s["stress"]] for s in segs], dtype=np.int8)
    sf = a.synth_frame
    nP = len(a.prior.cep)
    j = np.clip(np.round(sf).astype(int), 0, nP - 1)
    n = min(T, len(a.real.cep))
    seg = a.seg_index[:n]
    tr = a.result.tracks
    f0p = tr["f0"][np.minimum((sf[:n] * HOP).astype(int), len(tr["f0"]) - 1)]
    vp = np.where(a.prior.voiced, np.clip(a.prior.per, 0.3, 1.0), 0.0)[j[:n]]
    vr = np.where(a.real.voiced, np.clip(a.real.per, 0.3, 1.0), 0.0)[:n]
    lf_real = np.where(a.real.voiced[:n], np.log(np.clip(a.real.f0[:n], 60, 500)), np.nan)
    ev_ok = a.prior_dur > 0
    return dict(
        R=a.real.cep[:n].astype(np.float32), P=a.prior.cep[j[:n]].astype(np.float32),
        ph=ph_e[seg], rel=a.rel_pos[:n].astype(np.float32), lc=left_e[seg], rc=right_e[seg], st=st_e[seg],
        vr=vr.astype(np.float32), vp=vp.astype(np.float32),
        lf_real=lf_real.astype(np.float32), lf_prior=np.log(f0p).astype(np.float32),
        pos=(np.arange(n) / max(1, n - 1)).astype(np.float32),
        e_ph=ph_e, e_st=st_e, e_ldr=np.log(np.maximum(a.real_dur, 1.0)).astype(np.float32),
        e_ldp=np.log(np.maximum(a.prior_dur, 1.0)).astype(np.float32), e_ok=ev_ok & (a.real_dur > 0),
        cost=np.float32(a.cost))


def stack(items):
    out = {}
    for k in items[0]:
        if k == "cost":
            out[k] = np.array([i[k] for i in items], dtype=np.float32)
            continue
        out[k] = np.concatenate([i[k] for i in items])
        if k in ("R", "P"):
            pass
    out["clip_of_frame"] = np.concatenate([np.full(len(i["ph"]), n, dtype=np.int32) for n, i in enumerate(items)])
    out["clip_of_event"] = np.concatenate([np.full(len(i["e_ph"]), n, dtype=np.int32) for n, i in enumerate(items)])
    return out
