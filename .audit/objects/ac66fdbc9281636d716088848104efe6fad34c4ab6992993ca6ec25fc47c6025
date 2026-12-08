"""Intake schema for the speech-rendering layer (schema id ``continuum.speech/1``).

An :class:`Utterance` is the *only* thing the renderers accept.  It is a flat,
ordered list of :class:`PhonemeEvent` (ARPAbet base symbol + stress, word index,
optional onset/duration in samples, optional F0 anchor) plus the word strings.

Validation rules (all violations are collected and raised together as
:class:`SchemaError`) are listed in ``RULES`` and documented in
``docs/specs/speech-rendering-layer.md``.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence

from ..language.phonemes import PHONEMES, VOWEL_SET

SCHEMA_VERSION = "continuum.speech/1"
SIL = "SIL"
ARPABET = set(PHONEMES) | {SIL}
IPA_TO_ARPA: Dict[str, str] = {}
for _k, _v in PHONEMES.items():
    IPA_TO_ARPA.setdefault(_v[6], _k)
IPA_TO_ARPA.update({"ə": "AH", "ɚ": "ER", "g": "G", "ɹ": "R", "ɾ": "T", "ʔ": "SIL"})

RULES = [
    "R1 schema_version == 'continuum.speech/1'",
    "R2 sample_rate in [8000, 48000]",
    "R3 symbol is an ARPAbet base symbol (39 phonemes) or 'SIL'",
    "R4 stress in {0,1,2,None}; only vowels may carry stress",
    "R5 word_index is None (SIL only) or an int in [0, len(words)) and non-decreasing over non-SIL events",
    "R6 duration is a positive int number of samples <= 3 s; onset is an int >= 0",
    "R7 onset implies duration; onsets are non-overlapping and non-decreasing (gaps render as silence)",
    "R8 f0_hz in [40, 800] when present",
    "R9 at least one non-SIL event",
]


class SchemaError(ValueError):
    def __init__(self, errors: Sequence[str]):
        self.errors = list(errors)
        super().__init__("; ".join(self.errors))


@dataclass
class PhonemeEvent:
    symbol: str
    stress: Optional[int] = None
    word_index: Optional[int] = None
    onset: Optional[int] = None        # samples
    duration: Optional[int] = None     # samples
    f0_hz: Optional[float] = None      # optional pitch anchor at the event centre

    @property
    def is_vowel(self) -> bool:
        return self.symbol in VOWEL_SET

    @property
    def token(self) -> str:
        return self.symbol + (str(self.stress) if self.stress is not None and self.is_vowel else "")

    def to_dict(self) -> dict:
        return {k: v for k, v in self.__dict__.items() if v is not None}


def parse_symbol(s: str):
    """'AH0' | 'AH' | 'ˈɑ' | 'SIL' -> (base, stress)."""
    s = s.strip()
    stress = None
    if s and s[0] in "ˈˌ":
        stress = 1 if s[0] == "ˈ" else 2
        s = s[1:]
    if s in IPA_TO_ARPA and s.upper() not in ARPABET:
        s = IPA_TO_ARPA[s]
    if s and s[-1] in "012" and s[:-1].upper() in VOWEL_SET:
        stress, s = int(s[-1]), s[:-1]
    return s.upper() if s.upper() in ARPABET else s, stress


@dataclass
class Utterance:
    sample_rate: int
    words: List[str]
    events: List[PhonemeEvent]
    meta: dict = field(default_factory=dict)
    schema_version: str = SCHEMA_VERSION

    # ------------------------------------------------------------ validation
    def problems(self) -> List[str]:
        e: List[str] = []
        if self.schema_version != SCHEMA_VERSION:
            e.append(f"R1 schema_version {self.schema_version!r}")
        if not isinstance(self.sample_rate, int) or not 8000 <= self.sample_rate <= 48000:
            e.append(f"R2 sample_rate {self.sample_rate!r}")
        last_word, last_end, any_phone = -1, 0, False
        max_dur = 3 * self.sample_rate if isinstance(self.sample_rate, int) else 10 ** 9
        for i, ev in enumerate(self.events):
            where = f"event {i} ({ev.symbol})"
            if ev.symbol not in ARPABET:
                e.append(f"R3 {where}: unknown symbol")
                continue
            if ev.symbol != SIL:
                any_phone = True
            if ev.stress is not None and (ev.stress not in (0, 1, 2) or ev.symbol not in VOWEL_SET):
                e.append(f"R4 {where}: bad stress {ev.stress!r}")
            if ev.symbol != SIL:
                wi = ev.word_index
                if not isinstance(wi, int) or not 0 <= wi < len(self.words):
                    e.append(f"R5 {where}: word_index {wi!r} out of range")
                elif wi < last_word:
                    e.append(f"R5 {where}: word_index decreases")
                else:
                    last_word = wi
            elif ev.word_index is not None and not 0 <= ev.word_index < len(self.words):
                e.append(f"R5 {where}: word_index {ev.word_index!r} out of range")
            if ev.duration is not None and (not isinstance(ev.duration, int) or not 1 <= ev.duration <= max_dur):
                e.append(f"R6 {where}: duration {ev.duration!r}")
            if ev.onset is not None:
                if not isinstance(ev.onset, int) or ev.onset < 0:
                    e.append(f"R6 {where}: onset {ev.onset!r}")
                elif ev.duration is None:
                    e.append(f"R7 {where}: onset without duration")
                elif ev.onset < last_end:
                    e.append(f"R7 {where}: overlaps previous event")
                else:
                    last_end = ev.onset + ev.duration
            elif ev.duration is not None and isinstance(ev.duration, int):
                last_end += ev.duration
            if ev.f0_hz is not None and not 40 <= ev.f0_hz <= 800:
                e.append(f"R8 {where}: f0_hz {ev.f0_hz!r}")
        if not any_phone:
            e.append("R9 no non-SIL events")
        return e

    def validate(self) -> "Utterance":
        p = self.problems()
        if p:
            raise SchemaError(p)
        return self

    # ------------------------------------------------------------- timing
    @property
    def is_timed(self) -> bool:
        return all(ev.duration is not None for ev in self.events)

    def timed(self) -> "Utterance":
        """Fill contiguous onsets from durations (all durations must be present)."""
        if not self.is_timed:
            raise ValueError("durations missing; run continuum.speech.duration.assign_durations first")
        t, out = 0, []
        for ev in self.events:
            on = ev.onset if ev.onset is not None else t
            out.append(replace(ev, onset=on))
            t = on + ev.duration
        return replace(self, events=out)

    @property
    def total_samples(self) -> int:
        u = self.timed()
        return max((e.onset + e.duration for e in u.events), default=0)

    # --------------------------------------------------------------- JSON
    def to_dict(self) -> dict:
        return {"schema_version": self.schema_version, "sample_rate": self.sample_rate,
                "words": list(self.words), "events": [e.to_dict() for e in self.events], "meta": self.meta}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict, time_unit: str = "samples") -> "Utterance":
        """Accepts the canonical dict.  time_unit='seconds' converts onset/duration
        (given as 'onset_s'/'duration_s' or in 'onset'/'duration') to integer samples,
        rounding half to even.  Symbols may be 'AH0', ('AH', stress) or IPA."""
        sr = int(d["sample_rate"])
        scale = sr if time_unit == "seconds" else 1
        evs = []
        for r in d["events"]:
            sym, st = parse_symbol(r["symbol"])
            stress = r.get("stress", st)
            def conv(k):
                v = r.get(k + "_s", r.get(k)) if time_unit == "seconds" else r.get(k)
                if v is None:
                    return None
                return int(round(v * scale)) if time_unit == "seconds" else v
            evs.append(PhonemeEvent(sym, stress, r.get("word_index"), conv("onset"), conv("duration"), r.get("f0_hz")))
        return cls(sr, list(d.get("words", [])), evs, dict(d.get("meta", {})), d.get("schema_version", SCHEMA_VERSION))

    @classmethod
    def from_json(cls, s: str, time_unit: str = "samples") -> "Utterance":
        return cls.from_dict(json.loads(s), time_unit)

    # ---------------------------------------------------------------- views
    def tokens(self) -> List[str]:
        return [e.token for e in self.events]

    def word_boundaries(self) -> List[int]:
        """Indices of events that start a new word."""
        out, last = [], None
        for i, e in enumerate(self.events):
            if e.symbol != SIL and e.word_index != last:
                out.append(i)
                last = e.word_index
        return out
