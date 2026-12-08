import numpy as np
import pytest

from continuum.language import (PARTICLE_DIM, PHONEME_TOKENS, Atom, decode_particle, ipa, particle,
                                phoneme_info, phonetic_spelling, pronounce, respell, cmudict_available)
from continuum.language.phonemes import PHONEMES, _rules


def test_particles_lossless_and_physical():
    for ch in "AZaz09 !é":
        p = particle(ch)
        assert len(p.vector) == PARTICLE_DIM and decode_particle(p.vector) == ch
    assert particle("a").charge == 1 and particle("t").charge == -1 and particle("!").charge == 0
    assert particle("e").mass < particle("z").mass
    assert particle("b").spin == 0.5 and particle("p").spin == -0.5
    with pytest.raises(ValueError):
        particle("€")


def test_atoms():
    a = Atom.from_word("Continuum")
    assert Atom.from_vectors(a.matrix()).word == "Continuum"
    assert a.nucleus == [1, 4, 6, 7]
    assert a.charge == 4 - 5
    assert a.vector().shape == (2 * PARTICLE_DIM,)
    assert not np.allclose(Atom.from_word("stop").vector(), Atom.from_word("pots").vector())  # order-aware
    assert Atom.from_word("stop").mass == pytest.approx(Atom.from_word("pots").mass)        # same particles


def test_pronounce_sources():
    p = pronounce("hello")
    assert p.phones in (["HH", "AH0", "L", "OW1"], ["HH", "EH0", "L", "OW1"])
    assert pronounce("hello", use_cmudict=False).source == "bundled"
    r = pronounce("zorblatch", use_cmudict=False)
    assert r.source == "rules" and all(t.rstrip("012") in PHONEMES for t in r.phones)
    assert _rules("ship") == ["SH", "IH1", "P"]
    if cmudict_available():
        assert pronounce("synthesizer").source == "cmudict"


def test_phoneme_table():
    assert len(PHONEMES) == 39 and len(PHONEME_TOKENS) == 1 + 24 + 45
    i = phoneme_info("IY1")
    assert i["kind"] == "vowel" and i["stress"] == 1 and i["F1"] < i["F2"]
    assert phoneme_info("S")["voiced"] is False


def test_phonetic_spelling():
    assert phonetic_spelling(["HH", "AH0", "L", "OW1"]) == "huh-LOH"
    assert phonetic_spelling(["M", "Y", "UW1", "Z", "IH0", "K"]) == "MYOO-zihk"
    assert ipa(["HH", "AH0", "L", "OW1"]) == "hʌlˈoʊ"
    out = respell("Time is sound")
    assert out.split()[0] == "TEYEM" and len(out.split()) == 3
