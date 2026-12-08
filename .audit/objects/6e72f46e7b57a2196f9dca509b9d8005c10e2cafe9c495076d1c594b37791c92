"""Closure-loop proof of concept.

A loop  s_{t+1} = D(f(C(s_t)))  feeds output back through the interface
(C = continualize, D = discretize, f = any signal transform, e.g. a synth stage).

Facts the tests check:
  * Identity closure: with f = id the loop is closed after one step (D o C = id).
  * Finite closure: the discrete state space has K^n points, so ANY deterministic
    loop reaches a fixed point or a cycle within K^n steps; run() detects which.
  * Contraction closure: f(x) = a*x + (1-a)*c with c canonical and 0 <= a < 1/2.
    Each centre sample moves more than half way to the target level, so every symbol
    moves >= 1 step toward its target without overshoot -> the loop closes on the
    target in <= K-1 steps. The continuous loop converges geometrically (Banach,
    Lipschitz constant a).
  * Quantisation trapping: for a >= 1/2 the discrete loop can freeze before the
    target (extra fixed points created by discretisation). Tested as a known property.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from ..core import Codec


@dataclass
class ClosureResult:
    closed: bool
    fixed_point: Optional[np.ndarray]
    cycle_length: int
    steps_to_close: int
    trajectory: List[np.ndarray] = field(default_factory=list)

    @property
    def is_fixed_point(self) -> bool:
        return self.closed and self.cycle_length == 1


class ClosureLoop:
    def __init__(self, codec: Codec, transform: Callable[[np.ndarray], np.ndarray]):
        self.codec = codec
        self.transform = transform

    def step(self, symbols) -> np.ndarray:
        x = self.codec.continualize(symbols)
        return self.codec.discretize(self.transform(x))

    def run(self, initial, max_iter: int = 10_000) -> ClosureResult:
        s = self.codec._check_symbols(initial)
        seen = {s.tobytes(): 0}
        traj = [s]
        for t in range(1, max_iter + 1):
            s = self.step(s)
            key = s.tobytes()
            traj.append(s)
            if key in seen:
                first = seen[key]
                cyc = t - first
                return ClosureResult(True, s if cyc == 1 else None, cyc, first, traj)
            seen[key] = t
        return ClosureResult(False, None, 0, max_iter, traj)


def contraction(target_signal: np.ndarray, alpha: float) -> Callable[[np.ndarray], np.ndarray]:
    c = np.asarray(target_signal, dtype=np.float64)
    if not 0.0 <= alpha < 1.0:
        raise ValueError("alpha must be in [0, 1)")
    return lambda x: alpha * x + (1.0 - alpha) * c


def iterate_continuous(f, x0, tol: float = 1e-12, max_iter: int = 10_000):
    """Iterate x <- f(x); return (x, list of successive step sizes)."""
    x = np.asarray(x0, dtype=np.float64)
    steps = []
    for _ in range(max_iter):
        y = f(x)
        d = float(np.max(np.abs(y - x))) if x.size else 0.0
        steps.append(d)
        x = y
        if d <= tol:
            break
    return x, steps


def identity_closes(codec: Codec, symbols) -> bool:
    loop = ClosureLoop(codec, lambda x: x)
    r = loop.run(symbols, max_iter=2)
    return r.is_fixed_point and r.steps_to_close == 0 and np.array_equal(r.fixed_point, np.asarray(symbols))
