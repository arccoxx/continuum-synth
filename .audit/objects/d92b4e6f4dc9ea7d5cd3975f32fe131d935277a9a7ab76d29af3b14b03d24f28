"""Adapters from existing ``continuum.language`` outputs to the speech schema.
Nothing in ``continuum.language`` is modified; this module only reads from it."""
from __future__ import annotations

import re
from typing import Optional

from ..language.phonemes import PHONEME_TOKENS, VOWEL_SET, pronounce
from .schema import SIL, PhonemeEvent, Utterance

PAUSE_MS = {",": 160, ";": 220, ":": 220, ".": 320, "!": 320, "?": 320}
_TOK = re.compile(r"[A-Za-z']+|[,.;:!?]")


def from_text(text: str, sample_rate: int = 22050, lead_ms: float = 60, tail_ms: float = 140,
              use_cmudict: bool = True) -> Utterance:
    """Text -> Utterance (untimed; durations come from the duration model).
    Punctuation becomes SIL events with fixed pause lengths."""
    words, ev = [], []
    if lead_ms:
        ev.append(PhonemeEvent(SIL, duration=int(round(lead_ms * sample_rate / 1000))))
    for tok in _TOK.findall(text):
        if tok in PAUSE_MS:
            if ev and ev[-1].symbol != SIL:
                ev.append(PhonemeEvent(SIL, duration=int(round(PAUSE_MS[tok] * sample_rate / 1000))))
            continue
        wi = len(words)
        words.append(tok)
        for p in pronounce(tok, use_cmudict).phones:
            base = p.rstrip("012")
            st = int(p[-1]) if p[-1] in "012" and base in VOWEL_SET else None
            ev.append(PhonemeEvent(base, st, wi))
    if tail_ms:
        if ev and ev[-1].symbol == SIL:
            ev.pop()
        ev.append(PhonemeEvent(SIL, duration=int(round(tail_ms * sample_rate / 1000))))
    return Utterance(sample_rate, words, ev, {"source": "text", "text": text}).validate()


def from_dual(dual, sample_rate: Optional[int] = None, use_dual_timing: bool = False) -> Utterance:
    """DualObject (phoneme mode from ``continuum.language.phonemes_to_dual``) -> Utterance.
    The symbols are read through the interface (``codec.discretize(dual.signal)``).  By default the
    structural timing of the dual (``codec.S`` samples/symbol) is ignored and the duration model is used;
    ``use_dual_timing=True`` honours it (every event gets duration codec.S * sample_rate/dual.sample_rate)."""
    if dual.meta.get("mode") != "phonemes":
        raise ValueError("DualObject must be in phoneme mode")
    sr = sample_rate or 22050
    syms = dual.codec.discretize(dual.signal)
    toks = [PHONEME_TOKENS[int(k)] for k in syms]
    word_texts = [w for w, _, _ in dual.meta["words"]]
    words, ev, wi = list(word_texts), [], -1
    dur = int(round(dual.codec.S * sr / dual.sample_rate)) if use_dual_timing else None
    for t in toks:
        if t == "SIL":
            wi += 1
            ev.append(PhonemeEvent(SIL, duration=dur if use_dual_timing else None))
            continue
        base = t.rstrip("012")
        st = int(t[-1]) if t[-1] in "012" and base in VOWEL_SET else None
        ev.append(PhonemeEvent(base, st, max(wi, 0), duration=dur))
    # leading/trailing SIL get explicit default lengths; interior SIL (word seps) are dropped
    keep = []
    for i, e in enumerate(ev):
        if e.symbol == SIL and 0 < i < len(ev) - 1:
            continue
        keep.append(e)
    for e in (keep[0], keep[-1]):
        if e.symbol == SIL and e.duration is None:
            e.duration = int(round((60 if e is keep[0] else 140) * sr / 1000))
    return Utterance(sr, words, keep, {"source": "dual"}).validate()
