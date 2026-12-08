"""Phoneme decomposition (ARPAbet, as used by CMUdict).

pronounce(word) tries, in order: CMUdict via the `pronouncing` package, a small
bundled table, then naive letter-to-sound rules. Each phoneme carries articulatory
features and (for vowels) approximate formants F1/F2 used for sonification.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List

# symbol: (kind, manner/height, place/backness, voiced, F1, F2, ipa, spelling)
PHONEMES: Dict[str, tuple] = {
    "AA": ("vowel", "open", "back", 1, 730, 1090, "ɑ", "ah"),
    "AE": ("vowel", "near-open", "front", 1, 660, 1720, "æ", "a"),
    "AH": ("vowel", "open-mid", "central", 1, 640, 1190, "ʌ", "uh"),
    "AO": ("vowel", "open-mid", "back", 1, 570, 840, "ɔ", "aw"),
    "AW": ("vowel", "diphthong", "back", 1, 700, 1200, "aʊ", "ow"),
    "AY": ("vowel", "diphthong", "front", 1, 700, 1500, "aɪ", "eye"),
    "EH": ("vowel", "open-mid", "front", 1, 530, 1840, "ɛ", "eh"),
    "ER": ("vowel", "mid", "central", 1, 490, 1350, "ɝ", "ur"),
    "EY": ("vowel", "diphthong", "front", 1, 480, 2100, "eɪ", "ay"),
    "IH": ("vowel", "near-close", "front", 1, 390, 1990, "ɪ", "ih"),
    "IY": ("vowel", "close", "front", 1, 270, 2290, "i", "ee"),
    "OW": ("vowel", "diphthong", "back", 1, 500, 900, "oʊ", "oh"),
    "OY": ("vowel", "diphthong", "back", 1, 550, 960, "ɔɪ", "oy"),
    "UH": ("vowel", "near-close", "back", 1, 440, 1020, "ʊ", "uu"),
    "UW": ("vowel", "close", "back", 1, 300, 870, "u", "oo"),
    "B": ("consonant", "stop", "bilabial", 1, 0, 0, "b", "b"),
    "CH": ("consonant", "affricate", "postalveolar", 0, 0, 0, "tʃ", "ch"),
    "D": ("consonant", "stop", "alveolar", 1, 0, 0, "d", "d"),
    "DH": ("consonant", "fricative", "dental", 1, 0, 0, "ð", "th"),
    "F": ("consonant", "fricative", "labiodental", 0, 0, 0, "f", "f"),
    "G": ("consonant", "stop", "velar", 1, 0, 0, "ɡ", "g"),
    "HH": ("consonant", "fricative", "glottal", 0, 0, 0, "h", "h"),
    "JH": ("consonant", "affricate", "postalveolar", 1, 0, 0, "dʒ", "j"),
    "K": ("consonant", "stop", "velar", 0, 0, 0, "k", "k"),
    "L": ("consonant", "liquid", "alveolar", 1, 0, 0, "l", "l"),
    "M": ("consonant", "nasal", "bilabial", 1, 0, 0, "m", "m"),
    "N": ("consonant", "nasal", "alveolar", 1, 0, 0, "n", "n"),
    "NG": ("consonant", "nasal", "velar", 1, 0, 0, "ŋ", "ng"),
    "P": ("consonant", "stop", "bilabial", 0, 0, 0, "p", "p"),
    "R": ("consonant", "liquid", "postalveolar", 1, 0, 0, "ɹ", "r"),
    "S": ("consonant", "fricative", "alveolar", 0, 0, 0, "s", "s"),
    "SH": ("consonant", "fricative", "postalveolar", 0, 0, 0, "ʃ", "sh"),
    "T": ("consonant", "stop", "alveolar", 0, 0, 0, "t", "t"),
    "TH": ("consonant", "fricative", "dental", 0, 0, 0, "θ", "th"),
    "V": ("consonant", "fricative", "labiodental", 1, 0, 0, "v", "v"),
    "W": ("consonant", "glide", "labial-velar", 1, 0, 0, "w", "w"),
    "Y": ("consonant", "glide", "palatal", 1, 0, 0, "j", "y"),
    "Z": ("consonant", "fricative", "alveolar", 1, 0, 0, "z", "z"),
    "ZH": ("consonant", "fricative", "postalveolar", 1, 0, 0, "ʒ", "zh"),
}
VOWEL_SET = {k for k, v in PHONEMES.items() if v[0] == "vowel"}

# Discrete alphabet for the shared interface: SIL + consonants + vowels x stress(0,1,2)
PHONEME_TOKENS: List[str] = ["SIL"] + [p for p in PHONEMES if p not in VOWEL_SET] + \
    [f"{v}{s}" for v in sorted(VOWEL_SET) for s in "012"]
TOKEN_INDEX = {t: i for i, t in enumerate(PHONEME_TOKENS)}

BUNDLED = {
    "hello": "HH AH0 L OW1", "world": "W ER1 L D", "time": "T AY1 M", "sound": "S AW1 N D",
    "music": "M Y UW1 Z IH0 K", "letter": "L EH1 T ER0", "word": "W ER1 D", "light": "L AY1 T",
    "river": "R IH1 V ER0", "is": "IH1 Z", "a": "AH0", "of": "AH1 V", "and": "AH0 N D",
    "the": "DH AH0", "are": "AA1 R", "particles": "P AA1 R T IH0 K AH0 L Z", "synth": "S IH1 N TH",
    "loop": "L UW1 P", "clock": "K L AA1 K", "phase": "F EY1 Z", "continuum": "K AH0 N T IH1 N Y UW0 AH0 M",
}

_RULES = [("tch", "CH"), ("sh", "SH"), ("ch", "CH"), ("th", "TH"), ("ph", "F"), ("ng", "NG"),
          ("ck", "K"), ("qu", "K W"), ("ee", "IY1"), ("oo", "UW1"), ("ea", "IY1"), ("ai", "EY1"),
          ("ay", "EY1"), ("ou", "AW1"), ("ow", "OW1"), ("oi", "OY1"), ("a", "AE1"), ("e", "EH1"),
          ("i", "IH1"), ("o", "AA1"), ("u", "AH1"), ("y", "IY0"), ("b", "B"), ("c", "K"), ("d", "D"),
          ("f", "F"), ("g", "G"), ("h", "HH"), ("j", "JH"), ("k", "K"), ("l", "L"), ("m", "M"),
          ("n", "N"), ("p", "P"), ("r", "R"), ("s", "S"), ("t", "T"), ("v", "V"), ("w", "W"),
          ("x", "K S"), ("z", "Z")]


def cmudict_available() -> bool:
    try:
        import pronouncing  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class Pronunciation:
    word: str
    phones: List[str]
    source: str  # "cmudict" | "bundled" | "rules"

    @property
    def tokens(self) -> List[str]:
        return self.phones


def _rules(word: str) -> List[str]:
    w = re.sub(r"[^a-z]", "", word.lower())
    if w.endswith("e") and len(w) > 2:
        w = w[:-1]  # silent final e
    out, i = [], 0
    while i < len(w):
        for g, ph in _RULES:
            if w.startswith(g, i):
                out.extend(ph.split())
                i += len(g)
                break
        else:
            i += 1
    # collapse doubled consonants, keep one primary stress
    dedup = [p for j, p in enumerate(out) if j == 0 or p != out[j - 1]]
    seen1 = False
    for j, p in enumerate(dedup):
        if p.endswith("1"):
            if seen1:
                dedup[j] = p[:-1] + "0"
            seen1 = True
    return dedup


def pronounce(word: str, use_cmudict: bool = True) -> Pronunciation:
    w = word.lower().strip()
    if use_cmudict and cmudict_available():
        import pronouncing
        ph = pronouncing.phones_for_word(w)
        if ph:
            return Pronunciation(word, ph[0].split(), "cmudict")
    if w in BUNDLED:
        return Pronunciation(word, BUNDLED[w].split(), "bundled")
    return Pronunciation(word, _rules(w), "rules")


def phoneme_info(token: str) -> dict:
    base = token.rstrip("012")
    kind, manner, place, voiced, f1, f2, ipa_s, spell = PHONEMES[base]
    stress = int(token[-1]) if token[-1] in "012" else None
    return {"base": base, "kind": kind, "manner": manner, "place": place, "voiced": bool(voiced),
            "F1": f1, "F2": f2, "ipa": ipa_s, "spelling": spell, "stress": stress}
