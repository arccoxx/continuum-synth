"""The shared discrete-continual interface.

Every object is simultaneously
  * a discrete symbol sequence  s in {0..K-1}^n   (the source of truth), and
  * a continuous time-signal    x in R^(n*S)      (S = samples per symbol).

continualize: s -> x   places symbol k at level L(k) = (2k+1)/K - 1 for S samples,
                       optionally with raised-cosine transitions between symbols.
discretize:   x -> s   reads the centre sample of each segment and quantises.

Invariants (tested):
  1. discretize(continualize(s)) == s                 (lossless, exact)
  2. continualize(discretize(x)) == x for canonical x (lossless on the image)
  3. project = continualize o discretize is idempotent
  4. decoding tolerates centre-sample noise with |e| < 1/K
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Protocol, Sequence

import numpy as np


class DiscreteContinual(Protocol):
    """Anything that can be viewed both ways."""

    @property
    def symbols(self) -> np.ndarray: ...

    @property
    def signal(self) -> np.ndarray: ...


class Codec:
    def __init__(self, alphabet_size: int, samples_per_symbol: int = 32, smooth: int = 0):
        if alphabet_size < 1:
            raise ValueError("alphabet_size must be >= 1")
        if samples_per_symbol < 1:
            raise ValueError("samples_per_symbol must be >= 1")
        max_smooth = (samples_per_symbol - 1) // 2
        if smooth < 0 or smooth > max_smooth:
            raise ValueError(f"smooth must be in [0, {max_smooth}] so segment centres stay flat")
        self.K = int(alphabet_size)
        self.S = int(samples_per_symbol)
        self.smooth = int(smooth)
        self.centre = self.S // 2
        self.levels = (2.0 * np.arange(self.K) + 1.0) / self.K - 1.0

    def __repr__(self) -> str:
        return f"Codec(K={self.K}, S={self.S}, smooth={self.smooth})"

    def __eq__(self, other) -> bool:
        return isinstance(other, Codec) and (self.K, self.S, self.smooth) == (other.K, other.S, other.smooth)

    @property
    def noise_margin(self) -> float:
        """Max |noise| at a segment centre that still decodes exactly."""
        return 1.0 / self.K

    def _check_symbols(self, symbols) -> np.ndarray:
        s = np.asarray(symbols, dtype=np.int64).reshape(-1)
        if s.size and (s.min() < 0 or s.max() >= self.K):
            raise ValueError(f"symbols must lie in [0, {self.K - 1}]")
        return s

    def continualize(self, symbols) -> np.ndarray:
        s = self._check_symbols(symbols)
        lv = self.levels[s]
        x = np.repeat(lv, self.S).astype(np.float64)
        if self.smooth and s.size > 1:
            m = self.smooth
            t = np.arange(2 * m)
            w = 0.5 - 0.5 * np.cos(np.pi * (t + 0.5) / (2 * m))
            b = np.arange(1, s.size) * self.S
            idx = b[:, None] - m + t[None, :]
            x[idx] = lv[:-1, None] * (1.0 - w[None, :]) + lv[1:, None] * w[None, :]
        return x

    def discretize(self, signal) -> np.ndarray:
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        if x.size % self.S:
            raise ValueError(f"signal length {x.size} is not a multiple of {self.S}")
        n = x.size // self.S
        c = x[np.arange(n) * self.S + self.centre]
        k = np.floor((c + 1.0) * self.K / 2.0).astype(np.int64)
        return np.clip(k, 0, self.K - 1)

    def project(self, signal) -> np.ndarray:
        return self.continualize(self.discretize(signal))

    def is_canonical(self, signal) -> bool:
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        if x.size % self.S:
            return False
        return bool(np.array_equal(self.project(x), x))


@dataclass
class DualObject:
    """A value that is both a symbol sequence and a time-signal."""

    codec: Codec
    _symbols: np.ndarray
    sample_rate: int = 48000
    labels: Optional[Sequence[str]] = None
    meta: dict = field(default_factory=dict)

    @classmethod
    def from_symbols(cls, symbols, codec: Codec, sample_rate: int = 48000, labels=None, **meta):
        return cls(codec, codec._check_symbols(symbols).copy(), sample_rate, labels, dict(meta))

    @classmethod
    def from_signal(cls, signal, codec: Codec, sample_rate: int = 48000, strict: bool = True, labels=None, **meta):
        x = np.asarray(signal, dtype=np.float64).reshape(-1)
        s = codec.discretize(x)
        if not np.array_equal(codec.continualize(s), x):
            if strict:
                raise ValueError("signal is not canonical; pass strict=False to project (lossy)")
            meta["projected"] = True
            meta["projection_residual"] = float(np.linalg.norm(codec.continualize(s) - x))
        return cls(codec, s, sample_rate, labels, dict(meta))

    @property
    def symbols(self) -> np.ndarray:
        return self._symbols.copy()

    @property
    def signal(self) -> np.ndarray:
        return self.codec.continualize(self._symbols)

    def __len__(self) -> int:
        return int(self._symbols.size)

    @property
    def duration(self) -> float:
        return len(self) * self.codec.S / self.sample_rate

    def decode_labels(self) -> list:
        if self.labels is None:
            raise ValueError("no label table attached")
        return [self.labels[k] for k in self._symbols]

    def map_symbols(self, f: Callable[[np.ndarray], np.ndarray]) -> "DualObject":
        return DualObject.from_symbols(f(self.symbols), self.codec, self.sample_rate, self.labels, **self.meta)

    def map_signal(self, f: Callable[[np.ndarray], np.ndarray], strict: bool = False) -> "DualObject":
        return DualObject.from_signal(f(self.signal), self.codec, self.sample_rate, strict, self.labels, **self.meta)

    def check_invariants(self) -> dict:
        x = self.signal
        s2 = self.codec.discretize(x)
        return {
            "discretize_continualize_identity": bool(np.array_equal(s2, self._symbols)),
            "signal_canonical": self.codec.is_canonical(x),
            "projection_idempotent": bool(np.array_equal(self.codec.project(self.codec.project(x)), self.codec.project(x))),
            "length_consistent": x.size == len(self) * self.codec.S,
        }
