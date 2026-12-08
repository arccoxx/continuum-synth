"""Oscillators driven by a phase signal in [0,1) (so any clock phase can drive them)."""
from __future__ import annotations

import numpy as np

from ..clock import PhaseAccumulator


def phase_from_freq(freq: float, n: int, sample_rate: int, phase: float = 0.0) -> np.ndarray:
    """Exact fixed-point phase ramp for a constant frequency."""
    ph, _ = PhaseAccumulator(freq, sample_rate, phase).process(n)
    return ph


def sine(phase):
    return np.sin(2.0 * np.pi * np.asarray(phase))


def _polyblep(t, dt):
    t = np.asarray(t, dtype=np.float64)
    y = np.zeros_like(t)
    if dt <= 0:
        return y
    a = t < dt
    x = t[a] / dt
    y[a] = x + x - x * x - 1.0
    b = t > 1.0 - dt
    x = (t[b] - 1.0) / dt
    y[b] = x * x + x + x + 1.0
    return y


def saw(phase, dt: float = 0.0):
    """Band-limited (polyBLEP) saw when dt = freq/sample_rate > 0."""
    p = np.asarray(phase, dtype=np.float64)
    return 2.0 * p - 1.0 - _polyblep(p, dt)


def square(phase, dt: float = 0.0, width: float = 0.5):
    p = np.asarray(phase, dtype=np.float64)
    y = np.where(p < width, 1.0, -1.0)
    if dt > 0:
        y = y + _polyblep(p, dt) - _polyblep((p - width) % 1.0, dt)
    return y


def triangle(phase):
    p = np.asarray(phase, dtype=np.float64)
    return 1.0 - 4.0 * np.abs(((p + 0.25) % 1.0) - 0.5)


def noise(n: int, seed: int = 0):
    return np.random.default_rng(seed).uniform(-1.0, 1.0, n)
