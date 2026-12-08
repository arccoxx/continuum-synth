"""Sample-accurate piecewise-linear ADSR."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ADSR:
    attack: float = 0.005   # seconds
    decay: float = 0.05
    sustain: float = 0.7    # level
    release: float = 0.1

    def segments(self, sample_rate: int):
        a = max(1, int(round(self.attack * sample_rate)))
        d = max(1, int(round(self.decay * sample_rate)))
        r = max(1, int(round(self.release * sample_rate)))
        return a, d, r

    def render(self, gate_samples: int, sample_rate: int) -> np.ndarray:
        """Envelope for a gate held `gate_samples`; length gate_samples + release."""
        a, d, r = self.segments(sample_rate)
        g = int(gate_samples)
        t = np.arange(g, dtype=np.float64)
        env = np.where(t < a, (t + 1) / a,
                       np.where(t < a + d, 1.0 - (1.0 - self.sustain) * (t - a + 1) / d, self.sustain))
        level = env[-1] if g else 0.0
        rel = level * (1.0 - np.arange(1, r + 1, dtype=np.float64) / r)
        return np.concatenate([env, rel])
