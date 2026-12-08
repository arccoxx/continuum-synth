import numpy as np

from continuum.language import phonemes_to_dual, sonify_text, text_to_dual


def test_letters_mode_lossless():
    t = "Letters are particles; words are atoms. Café!"
    d = text_to_dual(t)
    assert "".join(d.decode_labels()) == t
    assert all(d.check_invariants().values())


def test_phoneme_mode_lossless():
    d = phonemes_to_dual("hello world")
    assert d.decode_labels() == ["SIL", "HH", "AH0", "L", "OW1", "SIL", "W", "ER1", "L", "D", "SIL"] or \
        d.decode_labels()[1:5] == ["HH", "EH0", "L", "OW1"]
    assert all(d.check_invariants().values())


def test_sonify_sentence():
    y, info = sonify_text("time is a river of sound", sample_rate=8000, bpm=140)
    assert info["roundtrip"] and all(info["invariants"].values())
    assert np.isfinite(y).all() and np.max(np.abs(y)) > 0
    assert info["embedding_sources"]["river"] == "numberbatch-mini"
    assert y.size / 8000 == info["seconds"]
