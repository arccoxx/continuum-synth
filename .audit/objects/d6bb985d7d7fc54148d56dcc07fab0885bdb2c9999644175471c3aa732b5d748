"""Text -> shared interface -> synth.

Two lossless text views on the discrete-continual interface:
  * letters mode  : latin-1 codes (K=256) -> DualObject; decodes to the exact text.
  * phoneme mode  : CMUdict/ARPAbet tokens with stress (K=len(PHONEME_TOKENS)),
                    SIL between words -> DualObject; decodes to the exact token list.
(text -> phonemes is many-to-one (homophones), so exact text lives in letters mode.)

sonify_text reads phoneme tokens back *from the continuous signal* (discretize),
then renders: vowels = source-filter additive voices (harmonics of a word pitch,
weighted by F1/F2 formant bumps) on the GPU-capable oscillator bank; fricatives =
noise; stops = short bursts; nasals/liquids/glides = low-formant voices. Each
word's pitch comes from its ConceptNet Numberbatch embedding; timing comes from a
16th-note TimeGenerator of the master clock (stressed vowels last 2 steps).
"""
from __future__ import annotations

import re
from typing import List, Optional

import numpy as np

from ..clock import MasterClock
from ..core import Codec, DualObject
from ..synth.envelopes import ADSR
from ..synth.render import NoteEvent, render_events
from .embeddings import Embeddings, load_numberbatch
from .phonemes import PHONEME_TOKENS, TOKEN_INDEX, phoneme_info, pronounce
from .spelling import respell

LATIN1 = [chr(i) for i in range(256)]
PENT = [0, 2, 4, 7, 9]


def words_of(text: str) -> List[str]:
    return re.findall(r"[A-Za-z']+", text)


def text_to_dual(text: str, samples_per_symbol: int = 32, sample_rate: int = 48000) -> DualObject:
    codes = [ord(c) for c in text]
    if any(c > 255 for c in codes):
        raise ValueError("letters mode covers latin-1")
    return DualObject.from_symbols(codes, Codec(256, samples_per_symbol), sample_rate, labels=LATIN1, mode="letters")


def phonemes_to_dual(text: str, samples_per_symbol: int = 64, sample_rate: int = 48000) -> DualObject:
    toks, words = ["SIL"], []
    for w in words_of(text):
        p = pronounce(w)
        words.append((w, p.phones, p.source))
        toks.extend(p.phones + ["SIL"])
    sym = [TOKEN_INDEX[t] for t in toks]
    return DualObject.from_symbols(sym, Codec(len(PHONEME_TOKENS), samples_per_symbol, smooth=8),
                                   sample_rate, labels=PHONEME_TOKENS, mode="phonemes", words=words)


def _formant_partials(f0: float, F1: float, F2: float, fmax: float = 5000.0, bw: float = 160.0):
    out = []
    h = 1
    while h * f0 < fmax:
        f = h * f0
        a = np.exp(-((f - F1) / bw) ** 2) + 0.6 * np.exp(-((f - F2) / (1.4 * bw)) ** 2) + 0.04 / h
        out.append((h, float(a)))
        h += 1
    return out


def sonify_text(text: str, sample_rate: int = 44100, bpm: float = 100,
                embeddings: Optional[Embeddings] = None, backend=None):
    dual = phonemes_to_dual(text, sample_rate=sample_rate)
    tokens = [PHONEME_TOKENS[k] for k in dual.codec.discretize(dual.signal)]   # through the interface
    emb = embeddings or load_numberbatch(vocab=[w for w in words_of(text)])
    clock = MasterClock(sample_rate, bpm)
    step = clock.beat_generator(4)
    step_len = int(step.period)

    # word index per token (SIL separates words)
    word_list = [w for w, _, _ in dual.meta["words"]]
    events, k, wi, emb_sources = [], 0, -1, {}
    for t in tokens:
        if t == "SIL":
            wi += 1
            k += 1
            continue
        word = word_list[wi]
        vec, src = emb.lookup(word)
        emb_sources[word] = src
        deg = PENT[int(np.floor((np.tanh(8 * float(vec[0])) + 1) / 2 * 4.999))]
        oct_ = 1 + int(float(vec[1]) > 0)
        f0 = 110.0 * oct_ * 2 ** (deg / 12)
        info = phoneme_info(t)
        start = step.tick_sample(k)
        n_steps = 2 if info["stress"] == 1 else 1
        dur = int(step_len * n_steps * 0.9)
        if info["kind"] == "vowel":
            amp = 0.35 if info["stress"] == 1 else 0.22
            events.append(NoteEvent(start, dur, f0, amp, partials=_formant_partials(f0, info["F1"], info["F2"]),
                                    env=ADSR(0.01, 0.05, 0.8, 0.04)))
        else:
            m = info["manner"]
            if m in ("fricative", "affricate"):
                events.append(NoteEvent(start, dur, f0, 0.12, partials=_formant_partials(f0, 300, 1500) if info["voiced"] else [(1, 0.0)],
                                        noise=0.85 if not info["voiced"] else 0.55, seed=k, env=ADSR(0.004, 0.03, 0.7, 0.03)))
            elif m == "stop":
                events.append(NoteEvent(start, max(1, dur // 4), f0, 0.2, partials=[(1, 0.3)], noise=0.9, seed=k,
                                        env=ADSR(0.001, 0.02, 0.2, 0.02)))
            else:  # nasal, liquid, glide
                F2 = {"nasal": 1000, "liquid": 1300, "glide": 900}[m]
                events.append(NoteEvent(start, dur, f0, 0.18, partials=_formant_partials(f0, 280, F2),
                                        env=ADSR(0.01, 0.04, 0.8, 0.03)))
        k += n_steps
    n = step.tick_sample(k) + int(0.3 * sample_rate)
    audio = render_events(events, n, sample_rate, backend)
    info = {
        "tokens": tokens,
        "roundtrip": tokens == dual.decode_labels(),
        "invariants": dual.check_invariants(),
        "respelling": respell(text),
        "embedding_sources": emb_sources,
        "events": len(events),
        "seconds": n / sample_rate,
    }
    return audio, info
