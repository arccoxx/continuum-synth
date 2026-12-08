"""Path A acceptance criteria, measured on the rendered audio (not on the parameters)."""
import numpy as np
import pytest

from continuum.speech import PhonemeEvent, Utterance, from_text
from continuum.speech.analysis import autocorr_pitch, lpc_formants, rms_db, voicing_flags
from continuum.speech.formant import Voice, synthesize
from continuum.speech.formant import table as T
from continuum.language.phonemes import VOWEL_SET

SR = 22050
ms = lambda m: int(round(m * SR / 1000))
STEADY = Voice(f0_mean=110, declination=0, accent=0, final_fall=0)


def vowel_utt(v, dur=400, stress=1):
    return Utterance(SR, ["x"], [PhonemeEvent("SIL", duration=ms(100)), PhonemeEvent(v, stress, 0, duration=ms(dur)),
                                  PhonemeEvent("SIL", duration=ms(100))])


@pytest.mark.parametrize("v", ["IY", "IH", "EH", "AE", "AA", "AO", "UH", "UW", "AH"])
def test_vowel_formant_tracks_within_tolerance(v):
    r = synthesize(vowel_utt(v), STEADY)
    f, _ = lpc_formants(r.audio[ms(250):ms(350)], SR)          # steady middle of the vowel
    tgt = np.array(T.VOWELS[v][0])
    assert len(f) >= 3
    rel = np.abs(f[:3] - tgt) / tgt
    assert rel[0] < 0.10 and rel[1] < 0.06 and rel[2] < 0.06, (v, f[:3], tgt)


def test_formant_scale_moves_formants():
    f1, _ = lpc_formants(synthesize(vowel_utt("EH"), Voice(f0_mean=110, formant_scale=1.0, declination=0, accent=0)).audio[ms(250):ms(350)], SR)
    f2, _ = lpc_formants(synthesize(vowel_utt("EH"), Voice(f0_mean=110, formant_scale=1.2, declination=0, accent=0)).audio[ms(250):ms(350)], SR)
    assert f2[1] / f1[1] == pytest.approx(1.2, rel=0.06)


def test_diphthong_glides():
    r = synthesize(vowel_utt("AY", 500), STEADY)
    f_a, _ = lpc_formants(r.audio[ms(100 + 60):ms(100 + 140)], SR)
    f_b, _ = lpc_formants(r.audio[ms(100 + 380):ms(100 + 460)], SR)
    assert f_b[1] > f_a[1] + 300 and f_b[0] < f_a[0] - 100              # F2 rises, F1 falls: /a/ -> /i/


def test_coarticulation_transition_into_vowel():
    """After /b/ F2 starts near the bilabial locus (low) and rises toward the vowel target."""
    u = Utterance(SR, ["x"], [PhonemeEvent("SIL", duration=ms(80)), PhonemeEvent("B", None, 0, duration=ms(80)),
                              PhonemeEvent("IY", 1, 0, duration=ms(400)), PhonemeEvent("SIL", duration=ms(80))])
    r = synthesize(u, STEADY)
    start = 80 + 80
    f0_, _ = lpc_formants(r.audio[ms(start + 5):ms(start + 40)], SR)
    f1_, _ = lpc_formants(r.audio[ms(start + 250):ms(start + 330)], SR)
    assert f1_[1] > f0_[1] + 150


def test_voiced_unvoiced_segmentation(demo_result):
    r = demo_result
    hop = int(0.005 * SR)
    voiced, f0, per, rms = voicing_flags(r.audio, SR, hop, thresh=0.4, floor_db=-40)
    ok = tot = 0
    for s in r.segments:
        if s["symbol"] == "SIL" or s["duration"] < ms(60):
            continue
        a, b = (s["onset"] + 0.3 * s["duration"]) / hop, (s["onset"] + 0.7 * s["duration"]) / hop
        sel = voiced[int(a):int(b) + 1]
        if s["symbol"] in VOWEL_SET or s["symbol"] in ("L", "R", "W", "Y", "M", "N", "NG"):
            ok += sel.mean(); tot += 1
        elif s["symbol"] in ("S", "SH", "F", "TH", "HH", "P", "T", "K", "CH"):
            ok += 1 - sel.mean(); tot += 1
    assert tot >= 12 and ok / tot > 0.85
    # f0 of voiced frames inside the configured contour range
    v = f0[voiced & (per > 0.6)]
    assert 70 < np.median(v) < 200


def test_durations_sample_accurate(demo_result):
    r = demo_result
    ut = r.utterance
    assert len(r.audio) == ut.total_samples
    assert [(s["onset"], s["duration"]) for s in r.segments] == [(e.onset, e.duration) for e in ut.events]
    assert all(b["onset"] == a["onset"] + a["duration"] for a, b in zip(r.segments, r.segments[1:]))
    # given (explicit) timing is honoured exactly
    u = from_text("hello")
    u.events[1].duration = 1111
    u.events[2].duration = 2222
    r2 = synthesize(u)
    assert (r2.segments[1]["duration"], r2.segments[2]["duration"]) == (1111, 2222)
    assert r2.segments[2]["onset"] == r2.segments[1]["onset"] + 1111


def test_acoustic_onset_matches_boundary():
    u = Utterance(SR, ["x"], [PhonemeEvent("SIL", duration=ms(300)), PhonemeEvent("AA", 1, 0, duration=ms(300)),
                              PhonemeEvent("SIL", duration=ms(300))])
    r = synthesize(u, Voice(noise_floor_db=None))
    env = np.abs(r.audio)
    thr = 0.1 * env.max()
    first = int(np.argmax(env > thr))
    assert abs(first - ms(300)) < ms(8)                      # onset within 8 ms of the scheduled sample
    last = len(env) - int(np.argmax(env[::-1] > thr))
    assert abs(last - ms(600)) < ms(40)                      # decays within the vowel + release


def test_no_clipping_and_finite(demo_result):
    y = demo_result.audio
    assert np.isfinite(y).all() and np.max(np.abs(y)) <= 0.95 and np.max(np.abs(y)) > 0.5
    for text in ["she sells sea shells", "zzz judge church", "a"]:
        z = synthesize(from_text(text)).audio
        assert np.isfinite(z).all() and np.max(np.abs(z)) <= 0.95


def test_energy_envelope_and_manner_classes(demo_result):
    r = demo_result
    rms = lambda sel: np.mean([rms_db(r.audio[s["onset"]:s["onset"] + s["duration"]]) for s in sel])
    stressed = [s for s in r.segments if s["symbol"] in VOWEL_SET and s["stress"] == 1]
    weak_fric = [s for s in r.segments if s["symbol"] in ("F", "TH", "V", "DH")]
    silence = [s for s in r.segments if s["symbol"] == "SIL"]
    assert rms(stressed) > rms(weak_fric) + 5
    assert rms(weak_fric) > rms(silence) + 3                     # a noise floor exists but speech is louder
    assert rms(silence) < rms(stressed) - 20                     # silence is quiet


def test_fricative_spectra_and_nasal_murmur():
    def seg(sym, stress=None):
        u = Utterance(SR, ["x"], [PhonemeEvent("SIL", duration=ms(60)), PhonemeEvent(sym, stress, 0, duration=ms(200)),
                                  PhonemeEvent("SIL", duration=ms(60))])
        r = synthesize(u, Voice(noise_floor_db=None))
        return r.audio[ms(60 + 40):ms(60 + 160)]
    def centroid(x):
        P = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        f = np.fft.rfftfreq(len(x), 1 / SR)
        return float((f * P).sum() / P.sum())
    s, sh, f = centroid(seg("S")), centroid(seg("SH")), centroid(seg("F"))
    assert s > 4500 and 2500 < sh < s - 700 and f > 1500
    m = seg("M")
    P = np.abs(np.fft.rfft(m * np.hanning(len(m)))) ** 2
    fr = np.fft.rfftfreq(len(m), 1 / SR)
    assert P[fr < 700].sum() > 0.6 * P.sum()                      # nasal murmur is low-frequency


def test_stop_structure_closure_burst_aspiration():
    u = Utterance(SR, ["x"], [PhonemeEvent("SIL", duration=ms(60)), PhonemeEvent("T", None, 0, duration=ms(120)),
                              PhonemeEvent("AA", 1, 0, duration=ms(250)), PhonemeEvent("SIL", duration=ms(60))])
    r = synthesize(u, Voice(noise_floor_db=None))
    on = ms(60)
    closure = r.audio[on:on + ms(40)]
    release = r.audio[on + ms(70):on + ms(120)]                   # burst + aspiration before voicing
    assert rms_db(release) > rms_db(closure) + 15


def test_deterministic_and_other_sample_rate():
    a = synthesize(from_text("hello world")).audio
    b = synthesize(from_text("hello world")).audio
    assert np.array_equal(a, b)
    r16 = synthesize(from_text("hello world", sample_rate=16000))
    assert r16.sample_rate == 16000 and len(r16.audio) == r16.utterance.total_samples and np.isfinite(r16.audio).all()


def test_render_speed_is_faster_than_realtime():
    import time
    t = time.perf_counter()
    r = synthesize(from_text("time is a river of sound and letters are particles of light"))
    assert (time.perf_counter() - t) / r.duration_s < 0.5
