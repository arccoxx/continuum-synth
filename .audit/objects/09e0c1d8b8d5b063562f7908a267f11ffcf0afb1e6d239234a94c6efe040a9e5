"""One measurable task: name the waveform that is playing, sample by sample.

A stream is a run of segments. Each segment is one of four oscillators from
``continuum.synth`` (sine, saw, square, triangle) at a random pitch and phase,
with a little noise. The stream is read through the shared interface
(``Codec.discretize``), so every method sees the same K-level symbols.

A linear ridge readout is fit on one stream and scored on another that has
different pitches. Classes are balanced, so chance is 0.25.
"""
from __future__ import annotations

import numpy as np

from ..core import Codec
from ..synth import oscillators as osc
from . import drive

WAVEFORMS = ("sine", "saw", "square", "triangle")
SAMPLE_RATE = 8000
SEGMENT = 400            # samples per segment (50 ms)
ALPHABET = 16            # quantisation levels
FREQ_RANGE = (100.0, 800.0)
AMPLITUDE = 0.9
NOISE_STD = 0.02


def make_stream(seed: int, segments: int = 60):
    """Return ``(signal, labels)``. ``segments`` must be a multiple of 4."""
    if segments % len(WAVEFORMS):
        raise ValueError("segments must be a multiple of 4 so classes are balanced")
    rng = np.random.default_rng(seed)
    order = rng.permutation(np.repeat(np.arange(len(WAVEFORMS)), segments // len(WAVEFORMS)))
    xs, ys = [], []
    for w in order:
        freq = float(rng.uniform(*FREQ_RANGE))
        phase = osc.phase_from_freq(freq, SEGMENT, SAMPLE_RATE, float(rng.uniform()))
        dt = freq / SAMPLE_RATE
        if w == 0:
            x = osc.sine(phase)
        elif w == 1:
            x = osc.saw(phase, dt)
        elif w == 2:
            x = osc.square(phase, dt)
        else:
            x = osc.triangle(phase)
        xs.append(AMPLITUDE * x + rng.normal(0.0, NOISE_STD, SEGMENT))
        ys.append(np.full(SEGMENT, int(w)))
    return np.concatenate(xs), np.concatenate(ys)


def ridge_classify(train_x, train_y, test_x, classes: int = len(WAVEFORMS), lam: float = 1e-2):
    """Ridge regression onto one-hot targets; the prediction is the largest output."""
    a = np.hstack([train_x, np.ones((len(train_x), 1))])
    targets = np.eye(classes)[train_y]
    weights = np.linalg.solve(a.T @ a + lam * np.eye(a.shape[1]), a.T @ targets)
    return (np.hstack([test_x, np.ones((len(test_x), 1))]) @ weights).argmax(axis=1)


def run_task(seed: int = 0, size: int = 48, segments: int = 60, include_pslm: bool = True) -> dict:
    """Accuracy of each method for one seed. Train and test streams never share a pitch draw."""
    codec = Codec(ALPHABET, 1)
    train_sig, train_y = make_stream(1000 + seed, segments)
    test_sig, test_y = make_stream(2000 + seed, segments)
    train_sym, test_sym = codec.discretize(train_sig), codec.discretize(test_sig)
    train_lev, test_lev = codec.levels[train_sym], codec.levels[test_sym]

    def score(train_x, test_x) -> float:
        return float(np.mean(ridge_classify(train_x, train_y, test_x) == test_y))

    delay_train = drive.delay_line_states(train_lev, size)
    delay_test = drive.delay_line_states(test_lev, size)
    result = {
        "chance": 1.0 / len(WAVEFORMS),
        "delay_line": score(delay_train, delay_test),
        "delay_line_squared": score(np.hstack([delay_train, delay_train ** 2]),
                                    np.hstack([delay_test, delay_test ** 2])),
        "textbook_esn": score(drive.esn_states(train_lev, size, seed), drive.esn_states(test_lev, size, seed)),
    }
    if include_pslm:
        result["pslm_reservoir"] = score(drive.pslm_states(train_sym, size, seed),
                                         drive.pslm_states(test_sym, size, seed))
        result["pslm_forgetting"] = drive.forgetting_curve_pslm(test_sym, size, seed)
        result["pslm_reservoir_v2"] = score(drive.pslm_v2_states(train_sym, ALPHABET, size, seed),
                                            drive.pslm_v2_states(test_sym, ALPHABET, size, seed))
        result["pslm_v2_forgetting"] = drive.forgetting_curve_pslm_v2(test_sym, ALPHABET, size, seed)
    result["esn_forgetting"] = drive.forgetting_curve_esn(test_lev, size, seed)
    result["samples_train"] = int(train_y.size)
    result["samples_test"] = int(test_y.size)
    result["seed"] = seed
    result["size"] = size
    return result
