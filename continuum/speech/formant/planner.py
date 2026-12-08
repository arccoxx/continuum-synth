"""Phoneme+timing -> parameter tracks.

1. ``build_units``: each timed event becomes one or more units (diphthongs: two) with
   formant targets, nasal coupling and a list of source sub-intervals.
2. ``rasterize``: per-frame tracks (hop = 2.5 ms): formants/bandwidths/nasal are blended with
   a linear transition centred on each unit boundary (coarticulation: transition half-width
   = min(25 ms, 0.4 x either neighbour), so boundaries stay sample-exact); source amplitudes and the
   parallel (frication/burst) spectra are taken from the sub-interval containing the frame centre.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np

from ..schema import SIL, Utterance
from ...language.phonemes import PHONEMES, VOWEL_SET
from . import table as T

HOP_S = 0.0025
TRANS_HALF_MS = 25.0


@dataclass
class Unit:
    on: int
    off: int
    event_index: int
    symbol: str
    tgt: Optional[np.ndarray] = None        # [F1,F2,F3,B1,B2,B3,nasal]
    nzero: float = 1000.0
    subs: List[dict] = field(default_factory=list)   # {'a':rel0,'b':rel1,'av','ah','af','fric':[(f,bw,a)]*3}
    kind: str = "sil"


def _vec(F, BW, nasal=0.0):
    return np.array([F[0], F[1], F[2], BW[0], BW[1], BW[2], nasal], dtype=np.float64)


def _ms(sr, ms):
    return int(round(ms * sr / 1000.0))


def _fric_triplet(spec):
    s = list(spec)[:3]
    while len(s) < 3:
        s.append((3000.0, 500.0, 0.0))
    return s


def build_units(utt: Utterance, formant_scale: float = 1.0, aspirate_ms: float = 45.0) -> List[Unit]:
    utt = utt.timed()
    sr = utt.sample_rate
    ev = utt.events
    units: List[Unit] = []
    for i, e in enumerate(ev):
        on, off = e.onset, e.onset + e.duration
        nxt = ev[i + 1] if i + 1 < len(ev) else None
        prv = ev[i - 1] if i > 0 else None
        s = e.symbol
        stressed = {1: 1.0, 2: 0.9}.get(e.stress, 0.78)
        if s == SIL:
            units.append(Unit(on, off, i, s, None, subs=[dict(a=0, b=off - on, av=0, ah=0, af=0, fric=[])], kind="sil"))
        elif s in VOWEL_SET:
            nas_next = 0.35 if (nxt is not None and nxt.symbol in ("M", "N", "NG")) else 0.0
            if s == "AH" and e.stress == 0:
                tg = [T.SCHWA]
            else:
                tg = T.VOWELS[s]
            av = stressed * T.VOWEL_GAIN.get(s, 1.0)
            if len(tg) == 1:
                units.append(Unit(on, off, i, s, _vec(tg[0], T.VOWEL_BW, nas_next),
                                  subs=[dict(a=0, b=off - on, av=av, ah=0.03, af=0, fric=[])], kind="vowel"))
            else:
                mid = on + int(0.45 * (off - on))
                units.append(Unit(on, mid, i, s, _vec(tg[0], T.VOWEL_BW, nas_next * 0.5),
                                  subs=[dict(a=0, b=mid - on, av=av, ah=0.03, af=0, fric=[])], kind="vowel"))
                units.append(Unit(mid, off, i, s, _vec(tg[1], T.VOWEL_BW, nas_next),
                                  subs=[dict(a=0, b=off - mid, av=av, ah=0.03, af=0, fric=[])], kind="vowel"))
        elif s in T.SONORANTS:
            f1, f2, f3, av, nc, nz = T.SONORANTS[s]
            bw = T.SONORANT_BW.get(s, T.VOWEL_BW)
            units.append(Unit(on, off, i, s, _vec((f1, f2, f3), bw, nc), nzero=nz or 1000.0,
                              subs=[dict(a=0, b=off - on, av=av, ah=0, af=0, fric=[])], kind="sonorant"))
        elif s == "HH":
            units.append(Unit(on, off, i, s, None, subs=[dict(a=0, b=off - on, av=0, ah=2.5, af=0, fric=[])], kind="hh"))
        elif s in T.FRIC:
            spec, lvl = T.FRIC[s]
            voiced = s in T.FRIC_VOICED
            units.append(Unit(on, off, i, s, None, subs=[dict(a=0, b=off - on, av=0.3 if voiced else 0.0, ah=0,
                                                            af=lvl, fric=_fric_triplet(spec), mod=voiced)], kind="fric"))
        elif s in T.STOPS or s in T.AFFRICATES:
            d = off - on
            if s in T.STOPS:
                place, voiced = T.STOPS[s]
                burst_n = min(_ms(sr, T.STOP_PLACE_BURST_MS[place]), max(1, d // 3))
                before_vowel = nxt is not None and (nxt.symbol in VOWEL_SET or nxt.symbol in ("L", "R", "W", "Y"))
                if voiced:
                    asp_n = 0
                else:
                    asp_n = min(_ms(sr, aspirate_ms if before_vowel else 8.0), int(0.45 * d)) if nxt is not None and nxt.symbol != SIL else 0
                clo = max(1, d - burst_n - asp_n)
                subs = [dict(a=0, b=clo, av=0.35 if voiced else 0.0, ah=0, af=0, fric=[], voicebar=voiced),
                        dict(a=clo, b=clo + burst_n, av=0.6 if voiced else 0.0, ah=0, af=4.8 if not voiced else 3.0,
                             fric=_fric_triplet(T.BURST[place]), mod=False)]
                if asp_n:
                    subs.append(dict(a=clo + burst_n, b=d, av=0, ah=2.0, af=0, fric=[]))
                else:
                    subs[-1]["b"] = d
                units.append(Unit(on, off, i, s, None, subs=subs, kind="stop"))
                units[-1].place = place  # type: ignore[attr-defined]
            else:
                fsym, voiced = T.AFFRICATES[s]
                spec, lvl = T.FRIC[fsym]
                clo = max(1, int(0.4 * d))
                subs = [dict(a=0, b=clo, av=0.35 if voiced else 0.0, ah=0, af=0, fric=[], voicebar=voiced),
                        dict(a=clo, b=d, av=0.3 if voiced else 0.0, ah=0, af=lvl * (0.8 if voiced else 1.0),
                             fric=_fric_triplet(spec), mod=voiced)]
                units.append(Unit(on, off, i, s, None, subs=subs, kind="stop"))
                units[-1].place = "alveolar"  # type: ignore[attr-defined]
        else:  # pragma: no cover
            raise ValueError(s)
    _fill_targets(units, formant_scale)
    return units


def _fill_targets(units: List[Unit], fs: float) -> None:
    n = len(units)
    vow = [k for k, u in enumerate(units) if u.kind in ("vowel",)]
    for k, u in enumerate(units):
        if u.tgt is not None:
            continue
        # neighbouring vowel (prefer next, then previous)
        nxtv = next((j for j in range(k + 1, n) if units[j].kind == "vowel"), None)
        prvv = next((j for j in range(k - 1, -1, -1) if units[j].kind == "vowel"), None)
        ref = units[nxtv] if nxtv is not None else (units[prvv] if prvv is not None else None)
        base = ref.tgt.copy() if ref is not None else _vec(T.SCHWA, T.VOWEL_BW)
        base[6] = 0.0
        if u.kind in ("stop", "fric") and u.symbol in T.LOCUS:
            f1, l2, l3, c2, c3 = T.LOCUS[u.symbol]
            base[0] = f1
            base[1] = l2 + c2 * (base[1] - l2)
            base[2] = l3 + c3 * (base[2] - l3)
            base[3:6] = (100, 150, 200) if u.kind == "fric" else base[3:6]
        elif u.kind == "sil":
            pass
        u.tgt = base
    for u in units:
        u.tgt = u.tgt.copy()
        u.tgt[:3] *= fs


def rasterize(units: List[Unit], total: int, sr: int, formant_scale: float = 1.0):
    hop = max(1, int(round(HOP_S * sr)))
    nf = total // hop + 2
    tc = np.minimum(np.arange(nf) * hop + hop // 2, max(0, total - 1)).astype(np.float64)
    onsets = np.array([u.on for u in units])
    idx = np.clip(np.searchsorted(onsets, tc, side="right") - 1, 0, len(units) - 1)
    tg = np.stack([u.tgt for u in units])            # [U,7]
    val = tg[idx].copy()
    trans_half = TRANS_HALF_MS * sr / 1000.0
    for k in range(1, len(units)):
        a, b = units[k - 1], units[k]
        bnd = b.on
        son = ("vowel", "sonorant")
        if a.kind in son and b.kind not in son:
            L = min(2 * trans_half, 0.4 * (a.off - a.on)); lo, hi = bnd - L, bnd
        elif b.kind in son and a.kind not in son:
            L = min(2 * trans_half, 0.4 * (b.off - b.on)); lo, hi = bnd, bnd + L
        else:
            h = min(trans_half, 0.2 * (a.off - a.on), 0.2 * (b.off - b.on)); lo, hi = bnd - h, bnd + h
        if hi - lo < 1:
            continue
        m = (tc >= lo) & (tc < hi)
        if not m.any():
            continue
        w = np.clip((tc[m] - lo) / (hi - lo), 0, 1)[:, None]
        val[m] = (1 - w) * tg[k - 1] + w * tg[k]

    nz = np.array([u.nzero for u in units])[idx]
    # sources
    av = np.zeros(nf); ah = np.zeros(nf); af = np.zeros(nf)
    fr = np.zeros((nf, 3, 3)); fr[:, :, 0] = 3000; fr[:, :, 1] = 500
    mod = np.zeros(nf, dtype=bool); vbar = np.zeros(nf, dtype=bool)
    for k, u in enumerate(units):
        for s in u.subs:
            lo, hi = u.on + s["a"], u.on + s["b"]
            m = (tc >= lo) & (tc < hi) if k < len(units) - 1 or True else None
            if not m.any():
                continue
            av[m] = s["av"]; ah[m] = s["ah"]; af[m] = s["af"]
            if s["fric"]:
                fr[m] = np.array(s["fric"], dtype=float)[None]
            mod[m] = s.get("mod", False); vbar[m] = s.get("voicebar", False)
    # voice bar: F1 pulled down to 200 handled through target F1 of stop units (already low)
    def smooth(x, n=3):
        if n <= 1:
            return x
        k = np.ones(n) / n
        return np.convolve(np.pad(x, (n // 2, n // 2), mode="edge"), k, mode="valid")
    av, ah = smooth(av), smooth(ah)
    return dict(hop=hop, tc=tc, F=val[:, :3], B=val[:, 3:6], nasal=val[:, 6], nzero=nz, av=av, ah=ah, af=af,
                fric=fr, mod=mod, vbar=vbar, unit_index=idx)
