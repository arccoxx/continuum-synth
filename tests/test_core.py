import numpy as np
import pytest

from continuum.core import Codec, DualObject


@pytest.mark.parametrize("K,S,m", [(2, 1, 0), (8, 16, 0), (8, 16, 7), (70, 64, 8), (256, 5, 2)])
def test_roundtrip_exact(K, S, m):
    rng = np.random.default_rng(K * S + m)
    c = Codec(K, S, m)
    s = rng.integers(0, K, 200)
    x = c.continualize(s)
    assert x.size == 200 * S
    assert np.array_equal(c.discretize(x), s)            # D o C = id
    assert c.is_canonical(x)                              # C o D = id on the image
    p = c.project(x + 0.3 / K * np.sin(np.arange(x.size)))
    assert np.array_equal(c.project(p), p)                # idempotent


def test_noise_margin():
    c = Codec(16, 8)
    s = np.arange(16)
    x = c.continualize(s)
    e = 0.999 * c.noise_margin * np.where(np.arange(x.size) % 2, 1, -1)
    assert np.array_equal(c.discretize(x + e), s)


def test_validation():
    with pytest.raises(ValueError):
        Codec(4, 4, smooth=2)
    with pytest.raises(ValueError):
        Codec(4, 4).continualize([4])
    with pytest.raises(ValueError):
        Codec(4, 4).discretize(np.zeros(5))
    assert Codec(1, 1).discretize(Codec(1, 1).continualize([0, 0])).tolist() == [0, 0]
    assert Codec(3, 2).continualize([]).size == 0


def test_dual_object():
    c = Codec(5, 12, smooth=3)
    d = DualObject.from_symbols([0, 4, 2, 2, 1], c, 1000, labels=list("abcde"))
    assert all(d.check_invariants().values())
    assert d.decode_labels() == list("aecc b".replace(" ", ""))
    d2 = DualObject.from_signal(d.signal, c)
    assert np.array_equal(d2.symbols, d.symbols)
    assert d.duration == pytest.approx(5 * 12 / 1000)
    with pytest.raises(ValueError):
        DualObject.from_signal(d.signal + 0.01, c)
    d3 = DualObject.from_signal(d.signal + 0.01, c, strict=False)
    assert d3.meta["projected"] and np.array_equal(d3.symbols, d.symbols)
    up = d.map_symbols(lambda s: (s + 1) % 5)
    assert up.symbols.tolist() == [1, 0, 3, 3, 2]
    neg = d.map_signal(lambda x: -x)                     # level symmetry: k -> K-1-k
    assert neg.symbols.tolist() == [4, 0, 2, 2, 3]
