import numpy as np
import pytest

from continuum.speech import PhonemeEvent, Utterance, assign_durations, from_text
from continuum.speech.duration import DUR
from continuum.speech.prosody import f0_contour


def ms(x, sr=22050):
    return int(round(x * sr / 1000))


def test_explicit_durations_are_preserved_and_rest_filled():
    u = from_text("hello world")
    u.events[2].duration = 1234
    t = assign_durations(u)
    assert t.events[2].duration == 1234
    assert all(e.duration >= 1 for e in t.events) and t.is_timed
    onsets = [e.onset for e in t.events]
    assert onsets == sorted(onsets) and onsets[0] == 0
    assert all(b.onset == a.onset + a.duration for a, b in zip(t.events, t.events[1:]))     # contiguous


def test_duration_rules():
    def vowel_dur(stress, tail=True):
        u = Utterance(22050, ["a", "b"], [PhonemeEvent("AE", stress, 0), PhonemeEvent("T", None, 0), PhonemeEvent("AE", 1, 1)])
        return assign_durations(u).events[0].duration
    assert vowel_dur(1) > vowel_dur(2) > vowel_dur(0)                        # stress lengthening
    u = from_text("a cat")
    t = assign_durations(u)
    ae = [e for e in t.events if e.symbol == "AE"][0]
    lo, hi = ms(DUR["AE"][1]) * 0.7, ms(DUR["AE"][0]) * 1.6
    assert lo < ae.duration < hi
    # pre-voiced vs pre-voiceless lengthening, rate scaling, final lengthening
    a = assign_durations(Utterance(22050, ["x", "y"], [PhonemeEvent("AE", 1, 0), PhonemeEvent("D", None, 0), PhonemeEvent("AA", 1, 1)])).events[0].duration
    b = assign_durations(Utterance(22050, ["x", "y"], [PhonemeEvent("AE", 1, 0), PhonemeEvent("T", None, 0), PhonemeEvent("AA", 1, 1)])).events[0].duration
    assert a > b
    fast = assign_durations(from_text("one two"), rate=2.0).total_samples
    slow = assign_durations(from_text("one two"), rate=1.0).total_samples
    assert fast < 0.65 * slow
    fin = assign_durations(from_text("go home"))
    last_vowel = [e for e in fin.events if e.symbol == "OW"][-1]
    first_vowel = [e for e in fin.events if e.symbol == "OW"][0]
    assert last_vowel.duration > first_vowel.duration


def test_f0_contour_shape():
    t = assign_durations(from_text("the cat sat on the mat"))
    x = np.arange(t.total_samples)
    f = f0_contour(t, x, f0_mean=120)
    assert np.all(f > 60) and np.all(f < 220) and np.isfinite(f).all()
    st = [e for e in t.events if e.stress == 1]
    centres = np.array([int(e.onset + e.duration / 2) for e in st])
    between = [int((a + b) / 2) for a, b in zip(centres, centres[1:])]
    g = f0_contour(t, x, f0_mean=120, accent=0.0)
    assert np.mean(f[centres] - g[centres]) > 10                              # pitch accents on stressed vowels
    assert np.mean(np.abs(f[between] - g[between])) < np.mean(f[centres] - g[centres])
    sp = [e for e in t.events if e.symbol != "SIL"]
    q = f[sp[0].onset: sp[0].onset + 100].mean(), f[sp[-1].onset + sp[-1].duration - 100: sp[-1].onset + sp[-1].duration].mean()
    assert q[0] > q[1]                                                        # declination + final fall


def test_f0_anchor_honoured():
    t = assign_durations(from_text("hello world"))
    k = [i for i, e in enumerate(t.events) if e.symbol == "OW"][0]
    t.events[k].f0_hz = 240.0
    x = np.arange(t.total_samples)
    f = f0_contour(t, x, f0_mean=120)
    c = int(t.events[k].onset + t.events[k].duration / 2)
    assert f[c] == pytest.approx(240.0, rel=0.01)
