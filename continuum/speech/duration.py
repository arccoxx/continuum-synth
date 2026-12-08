"""Duration model (Klatt 1979 / Allen-Hunnicutt-Klatt 1987 style), all in milliseconds.

dur = MIN + (INH - MIN) * PCT/100, PCT set by stress; then multiplicative rules:
phrase-final lengthening, pre-pausal coda, vowel before voiced vs voiceless obstruent,
rate. Events that already carry a ``duration`` are never changed (explicit timing wins)."""
from __future__ import annotations

from dataclasses import replace
from typing import Dict, Optional

from ..language.phonemes import PHONEMES, VOWEL_SET
from .schema import SIL, Utterance

# symbol: (inherent ms, minimum ms)
DUR: Dict[str, tuple] = {
    "AA": (240, 100), "AE": (230, 80), "AH": (140, 60), "AO": (240, 100), "AW": (260, 100), "AY": (250, 150),
    "EH": (150, 70), "ER": (180, 80), "EY": (190, 100), "IH": (120, 40), "IY": (190, 55), "OW": (220, 80),
    "OY": (280, 150), "UH": (160, 50), "UW": (210, 60),
    "B": (85, 60), "CH": (120, 50), "D": (75, 50), "DH": (50, 30), "F": (100, 80), "G": (80, 60), "HH": (60, 30),
    "JH": (110, 50), "K": (80, 60), "L": (70, 40), "M": (70, 60), "N": (60, 50), "NG": (95, 60), "P": (90, 50),
    "R": (80, 40), "S": (105, 60), "SH": (105, 80), "T": (75, 50), "TH": (90, 60), "V": (60, 40), "W": (80, 50),
    "Y": (80, 40), "Z": (75, 40), "ZH": (70, 40),
}
STRESS_PCT = {1: 100.0, 2: 85.0, 0: 55.0, None: 55.0}
VOICED_OBSTRUENT = {"B", "D", "G", "JH", "V", "Z", "ZH", "DH"}
VOICELESS_OBSTRUENT = {"P", "T", "K", "CH", "F", "S", "SH", "TH", "HH"}


def base_ms(symbol: str, stress: Optional[int]) -> float:
    inh, mn = DUR[symbol]
    if symbol in VOWEL_SET:
        return mn + (inh - mn) * STRESS_PCT.get(stress, 55.0) / 100.0
    return mn + (inh - mn) * 0.75  # consonants: mostly inherent


def assign_durations(utt: Utterance, rate: float = 1.0, final_lengthening: float = 1.35,
                     scale=None) -> Utterance:
    """Return a copy of ``utt`` where every missing duration is predicted.
    ``scale``: optional callable (symbol, stress) -> multiplicative factor (used by the fitted path)."""
    ev = [replace(e) for e in utt.events]
    n = len(ev)
    sr = utt.sample_rate
    # last vowel before the final pause / end of utterance defines the phrase-final syllable
    for i, e in enumerate(ev):
        if e.duration is not None:
            continue
        if e.symbol == SIL:
            e.duration = int(round(100 * sr / 1000))
            continue
        ms = base_ms(e.symbol, e.stress)
        nxt = ev[i + 1].symbol if i + 1 < n else SIL
        if e.symbol in VOWEL_SET:
            if nxt in VOICED_OBSTRUENT:
                ms *= 1.15
            elif nxt in VOICELESS_OBSTRUENT:
                ms *= 0.9
        # phrase-final: this event and following events up to the next SIL/pause, if that pause follows
        j = i
        while j + 1 < n and ev[j + 1].symbol != SIL and ev[j + 1].word_index == e.word_index:
            j += 1
        at_phrase_end = (j + 1 >= n or ev[j + 1].symbol == SIL) and (j + 2 >= n or ev[j + 1].symbol == SIL)
        if at_phrase_end:
            # only the last syllable (from last vowel to the end of word)
            k = j
            while k >= 0 and ev[k].symbol not in VOWEL_SET and ev[k].word_index == e.word_index:
                k -= 1
            if k >= 0 and i >= k:
                ms *= final_lengthening
        if scale is not None:
            ms *= float(scale(e.symbol, e.stress))
        ms /= rate
        e.duration = max(1, int(round(ms * sr / 1000)))
    out = replace(utt, events=ev)
    return out.timed()
