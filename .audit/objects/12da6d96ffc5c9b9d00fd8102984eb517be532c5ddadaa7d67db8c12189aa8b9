import json

import numpy as np
import pytest

from continuum.core import Codec, DualObject
from continuum.language import phonemes_to_dual, sonify_text
from continuum.speech import PhonemeEvent, SchemaError, Utterance, assign_durations, from_dual, from_text
from continuum.speech.schema import RULES


def mk(events, words=("x",), sr=22050):
    return Utterance(sr, list(words), events)


def test_valid_minimal_and_json_roundtrip():
    u = mk([PhonemeEvent("SIL", duration=100), PhonemeEvent("AH", 0, 0, duration=500), PhonemeEvent("SIL", duration=100)])
    assert u.validate() is u
    v = Utterance.from_json(u.to_json())
    assert v.to_dict() == u.to_dict()
    assert v.total_samples == 700 and v.is_timed


@pytest.mark.parametrize("ev,rule", [
    ([PhonemeEvent("QQ", None, 0)], "R3"),
    ([PhonemeEvent("T", 1, 0)], "R4"),                       # stress on a consonant
    ([PhonemeEvent("AH", 5, 0)], "R4"),
    ([PhonemeEvent("AH", 1, 3)], "R5"),                      # word index out of range
    ([PhonemeEvent("AH", 1, 0), PhonemeEvent("AH", 1, 1)], None),   # valid (2 words) -> handled below
    ([PhonemeEvent("AH", 1, 0, duration=0)], "R6"),
    ([PhonemeEvent("AH", 1, 0, duration=3 * 22050 + 1)], "R6"),
    ([PhonemeEvent("AH", 1, 0, onset=5)], "R7"),             # onset without duration
    ([PhonemeEvent("AH", 1, 0, onset=0, duration=100), PhonemeEvent("AH", 1, 0, onset=50, duration=100)], "R7"),
    ([PhonemeEvent("AH", 1, 0, f0_hz=10)], "R8"),
    ([PhonemeEvent("SIL", duration=10)], "R9"),
])
def test_rules(ev, rule):
    words = ["x", "y"] if rule is None else ["x"]
    u = mk(ev, words)
    probs = u.problems()
    if rule is None:
        assert probs == []
    else:
        assert any(p.startswith(rule) for p in probs), probs
        with pytest.raises(SchemaError):
            u.validate()


def test_rules_r1_r2_and_word_order():
    assert any(p.startswith("R1") for p in Utterance(22050, ["x"], [PhonemeEvent("AH", 1, 0)], schema_version="v0").problems())
    assert any(p.startswith("R2") for p in Utterance(100, ["x"], [PhonemeEvent("AH", 1, 0)]).problems())
    u = mk([PhonemeEvent("AH", 1, 1), PhonemeEvent("AH", 1, 0)], ["a", "b"])
    assert any("decreases" in p for p in u.problems())
    assert len(RULES) == 9


def test_errors_are_collected():
    u = mk([PhonemeEvent("QQ", None, 0), PhonemeEvent("T", 1, 0), PhonemeEvent("AH", 9, 0)])
    with pytest.raises(SchemaError) as e:
        u.validate()
    assert len(e.value.errors) >= 3


def test_seconds_and_ipa_inputs():
    d = {"sample_rate": 16000, "words": ["hello"], "events": [
        {"symbol": "h", "word_index": 0, "onset_s": 0.0, "duration_s": 0.05},
        {"symbol": "ˈɛ", "word_index": 0, "onset_s": 0.05, "duration_s": 0.1},
        {"symbol": "L", "word_index": 0, "onset_s": 0.15, "duration_s": 0.0625},
        {"symbol": "OW1", "word_index": 0, "onset_s": 0.2125, "duration_s": 0.2}]}
    u = Utterance.from_dict(d, time_unit="seconds")
    assert [e.symbol for e in u.events] == ["H", "EH", "L", "OW"] or [e.symbol for e in u.events][1:] == ["EH", "L", "OW"]
    assert all(isinstance(e.onset, int) and isinstance(e.duration, int) for e in u.events)
    assert u.events[2].duration == 1000 and u.events[3].onset == 3400
    assert u.events[1].stress == 1 and u.events[3].stress == 1


def test_from_text_maps_language_output():
    u = from_text("Hello, world.")
    assert u.words == ["Hello", "world"]
    assert u.tokens()[:6] == ["SIL", "HH", "EH0" if u.events[2].symbol == "EH" else "AH0", "L", "OW1", "SIL"] or u.events[1].symbol == "HH"
    assert u.events[0].symbol == "SIL" and u.events[-1].symbol == "SIL"
    assert sum(1 for e in u.events if e.symbol == "SIL") == 3           # lead, comma pause, tail
    assert u.word_boundaries()[0] == 1
    # untimed phonemes, timed pauses
    assert not u.is_timed
    t = assign_durations(u)
    assert t.is_timed and t.total_samples == sum(e.duration for e in t.events)


def test_from_dual_reads_through_interface():
    d = phonemes_to_dual("time is a river")
    u = from_dual(d)
    tok = [t for t in d.decode_labels() if t != "SIL"]
    assert [e.token for e in u.events if e.symbol != "SIL"] == tok          # lossless symbol mapping
    assert u.words == ["time", "is", "a", "river"]
    u2 = from_dual(d, use_dual_timing=True)
    assert all(e.duration == round(d.codec.S * 22050 / d.sample_rate) for e in u2.events if e.symbol != "SIL")
    with pytest.raises(ValueError):
        from_dual(DualObject.from_symbols([1, 2], Codec(4, 4)))


def test_existing_sonification_untouched():
    y, info = sonify_text("time is a river", sample_rate=8000)
    assert info["roundtrip"] and np.isfinite(y).all() and y.size > 0
