import numpy as np

from continuum.core import Codec
from continuum.loop import ClosureLoop, contraction, identity_closes, iterate_continuous


def test_identity_closure():
    c = Codec(12, 16, smooth=4)
    s = np.random.default_rng(0).integers(0, 12, 64)
    assert identity_closes(c, s)


def test_contraction_closes_on_target_within_K_minus_1():
    K = 16
    c = Codec(K, 8)
    rng = np.random.default_rng(1)
    target = rng.integers(0, K, 50)
    loop = ClosureLoop(c, contraction(c.continualize(target), alpha=0.3))
    for _ in range(20):
        r = loop.run(rng.integers(0, K, 50))
        assert r.is_fixed_point and np.array_equal(r.fixed_point, target)
        assert r.steps_to_close <= K - 1
        # monotone: distance to target never increases
        dists = [np.abs(s - target).sum() for s in r.trajectory]
        assert all(a >= b for a, b in zip(dists, dists[1:]))


def test_continuous_loop_converges_geometrically():
    c = Codec(8, 4)
    target = c.continualize([1, 5, 7, 0])
    f = contraction(target, 0.6)
    x, steps = iterate_continuous(f, np.zeros_like(target), tol=1e-12)
    assert np.allclose(x, target, atol=1e-11)
    ratios = [b / a for a, b in zip(steps, steps[1:]) if a > 1e-9]
    assert np.allclose(ratios, 0.6, atol=1e-6)            # Lipschitz constant = alpha


def test_quantization_trapping_documented():
    c = Codec(8, 4)
    target = np.array([7, 7, 7])
    loop = ClosureLoop(c, contraction(c.continualize(target), alpha=0.9))
    r = loop.run([6, 6, 6])
    assert r.is_fixed_point and r.fixed_point.tolist() == [6, 6, 6]   # stuck before target


def test_any_loop_closes_finite_state():
    c = Codec(5, 4)
    loop = ClosureLoop(c, lambda x: -np.roll(x, 4))           # negate + rotate one symbol
    r = loop.run([0, 1, 2, 3])
    assert r.closed and r.cycle_length > 1 and r.fixed_point is None
    sat = ClosureLoop(c, lambda x: np.tanh(2 * x))
    r2 = sat.run([0, 1, 2, 3, 4])
    assert r2.closed and r2.is_fixed_point
