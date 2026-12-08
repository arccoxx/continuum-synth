"""Phonetic spelling generation: ARPAbet -> readable respelling ('huh-LOH') and IPA."""
from __future__ import annotations

from typing import List

from .phonemes import PHONEMES, VOWEL_SET, pronounce


def _syllables(phones: List[str]) -> List[List[str]]:
    """Each syllable = consonants before a vowel + the vowel; trailing consonants join the last.
    A two-consonant cluster between vowels is split (coda | onset)."""
    sylls, cur = [], []
    for p in phones:
        cur.append(p)
        if p.rstrip("012") in VOWEL_SET:
            sylls.append(cur)
            cur = []
    if cur:
        if sylls:
            sylls[-1].extend(cur)
        else:
            sylls.append(cur)
    for i in range(1, len(sylls)):
        onset = []
        for p in sylls[i]:
            if p.rstrip("012") in VOWEL_SET:
                break
            onset.append(p)
        if len(onset) >= 2:  # move first consonant to previous coda
            sylls[i - 1].append(sylls[i].pop(0))
    return sylls


def phonetic_spelling(phones: List[str]) -> str:
    parts = []
    for syl in _syllables(phones):
        txt = "".join(PHONEMES[p.rstrip("012")][7] for p in syl)
        stressed = any(p.endswith("1") for p in syl)
        parts.append(txt.upper() if stressed else txt)
    return "-".join(parts)


def ipa(phones: List[str]) -> str:
    out = []
    for p in phones:
        sym = PHONEMES[p.rstrip("012")][6]
        if p.endswith("1"):
            sym = "ˈ" + sym
        elif p.endswith("2"):
            sym = "ˌ" + sym
        out.append(sym)
    return "".join(out)


def respell(text: str) -> str:
    words = [w for w in "".join(c if c.isalpha() or c == "'" else " " for c in text).split()]
    return " ".join(phonetic_spelling(pronounce(w).phones) for w in words)
