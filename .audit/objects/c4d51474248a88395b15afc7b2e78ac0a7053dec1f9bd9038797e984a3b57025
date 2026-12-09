"""Turn a symbol stream into one feature vector per time step.

Three ways, all the same width, so one readout can be compared across them:

* ``pslm_states``       the frozen integer reservoir from pure-symbolic-lm (imported).
* ``esn_states``        a textbook leaky echo-state network (tanh units, numpy).
* ``delay_line_states`` no reservoir: the last ``size`` signal values.

``forgetting_curve_*`` measure the echo-state property: start one reservoir
from two different states, feed both the same input, and see whether the
states come together. A reservoir that never forgets its start is a function
of its whole history, and a readout cannot generalise from it.
"""
from __future__ import annotations

import numpy as np

try:  # the cross-repo link; needs Python >= 3.11 (pslm's own requirement)
    from pslm.reservoir.spec import make_spec as _pslm_make_spec
    from pslm.reservoir.spec import make_spec_v2 as _pslm_make_spec_v2
    from pslm.reservoir.substrate import Reservoir as _PslmReservoir
    from pslm.reservoir.substrate_v2 import ONE as _PSLM_ONE
    from pslm.reservoir.substrate_v2 import ReservoirV2 as _PslmReservoirV2
    PSLM_AVAILABLE = True
except ImportError:  # pragma: no cover - exercised only where pslm cannot be installed
    _pslm_make_spec = _pslm_make_spec_v2 = None
    _PslmReservoir = _PslmReservoirV2 = None
    _PSLM_ONE = 4096
    PSLM_AVAILABLE = False


def _need_pslm():
    if not PSLM_AVAILABLE:
        raise ImportError(
            "pslm is not installed. Install the pinned link with: pip install -e '.[link]' (Python >= 3.11)"
        )


def pslm_reservoir(size: int = 48, seed: int = 0):
    """The pure-symbolic-lm reservoir with that repo's own precommitted settings."""
    _need_pslm()
    return _PslmReservoir.generate(_pslm_make_spec(size, seed))


def pslm_states(symbols, size: int = 48, seed: int = 0) -> np.ndarray:
    """State after each symbol, scaled to [-1, 1]. Shape (len(symbols), size)."""
    res = pslm_reservoir(size, seed)
    clip = float(res.spec.clip)
    state = res.zeros()
    out = np.empty((len(symbols), size), dtype=np.float64)
    for i, s in enumerate(np.asarray(symbols, dtype=np.int64)):
        state = res.step(state, str(int(s)))
        out[i] = state
    return out / clip


def pslm_v2_reservoir(size: int = 48, seed: int = 0):
    """Version 2 of the pslm reservoir (saturating, contracting, numeric input), its own settings."""
    _need_pslm()
    return _PslmReservoirV2.generate(_pslm_make_spec_v2(size, seed))


def level_to_fixed(symbols, alphabet_size: int) -> list:
    """Codec level of each symbol, (2k+1)/K - 1, as an integer in pslm fixed point (ONE = 1.0)."""
    return [((2 * int(k) + 1) * _PSLM_ONE) // alphabet_size - _PSLM_ONE for k in np.asarray(symbols, dtype=np.int64)]


def pslm_v2_states(symbols, alphabet_size: int, size: int = 48, seed: int = 0) -> np.ndarray:
    """State after each symbol, driven through the numeric input, scaled to [-1, 1]."""
    res = pslm_v2_reservoir(size, seed)
    state = res.zeros()
    values = level_to_fixed(symbols, alphabet_size)
    out = np.empty((len(values), size), dtype=np.float64)
    for i, value in enumerate(values):
        state = res.step_value(state, value)
        out[i] = state
    return out / float(_PSLM_ONE)


def _esn_weights(size: int, seed: int, spectral_radius: float):
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(size, size)) * (rng.uniform(size=(size, size)) < 0.1)
    w *= spectral_radius / np.max(np.abs(np.linalg.eigvals(w)))
    w_in = rng.uniform(-1.0, 1.0, size)
    bias = rng.uniform(-0.1, 0.1, size)
    return w, w_in, bias


def esn_states(levels, size: int = 48, seed: int = 0, spectral_radius: float = 0.9,
               leak: float = 0.3, start=None) -> np.ndarray:
    """Leaky tanh echo-state network driven by signal levels in [-1, 1]."""
    w, w_in, bias = _esn_weights(size, seed, spectral_radius)
    state = np.zeros(size) if start is None else np.asarray(start, dtype=np.float64).copy()
    levels = np.asarray(levels, dtype=np.float64)
    out = np.empty((levels.size, size), dtype=np.float64)
    for i, u in enumerate(levels):
        state = (1.0 - leak) * state + leak * np.tanh(w @ state + w_in * u + bias)
        out[i] = state
    return out


def delay_line_states(levels, size: int = 48) -> np.ndarray:
    """Column d holds the signal delayed by d steps (zeros before the start)."""
    levels = np.asarray(levels, dtype=np.float64)
    out = np.zeros((levels.size, size), dtype=np.float64)
    for d in range(min(size, levels.size)):
        out[d:, d] = levels[: levels.size - d]
    return out


CHECKPOINTS = (1, 10, 100, 1000)


def forgetting_curve_pslm(symbols, size: int = 48, seed: int = 0, checkpoints=CHECKPOINTS) -> dict:
    """Units (out of ``size``) that still differ between two starts, at each checkpoint."""
    res = pslm_reservoir(size, seed)
    rng = np.random.default_rng(seed + 7919)
    a = res.zeros()
    b = tuple(int(v) for v in rng.integers(-res.spec.clip, res.spec.clip + 1, size))
    curve = {}
    for i, s in enumerate(np.asarray(symbols, dtype=np.int64), 1):
        a = res.step(a, str(int(s)))
        b = res.step(b, str(int(s)))
        if i in checkpoints:
            curve[i] = sum(x != y for x, y in zip(a, b))
    return curve


def forgetting_curve_esn(levels, size: int = 48, seed: int = 0, checkpoints=CHECKPOINTS) -> dict:
    """Largest absolute state difference between two starts, at each checkpoint."""
    rng = np.random.default_rng(seed + 7919)
    top = max(checkpoints)
    levels = np.asarray(levels, dtype=np.float64)[:top]
    a = esn_states(levels, size, seed)
    b = esn_states(levels, size, seed, start=rng.uniform(-1.0, 1.0, size))
    return {i: float(np.max(np.abs(a[i - 1] - b[i - 1]))) for i in checkpoints if i <= levels.size}


def forgetting_curve_pslm_v2(symbols, alphabet_size: int, size: int = 48, seed: int = 0,
                             checkpoints=CHECKPOINTS) -> dict:
    """Largest state difference between two starts, in fixed-point counts (4096 = 1.0)."""
    res = pslm_v2_reservoir(size, seed)
    rng = np.random.default_rng(seed + 7919)
    a = res.zeros()
    b = tuple(int(v) for v in rng.integers(-_PSLM_ONE, _PSLM_ONE + 1, size))
    curve = {}
    for i, value in enumerate(level_to_fixed(symbols, alphabet_size), 1):
        a = res.step_value(a, value)
        b = res.step_value(b, value)
        if i in checkpoints:
            curve[i] = max(abs(x - y) for x, y in zip(a, b))
    return curve
