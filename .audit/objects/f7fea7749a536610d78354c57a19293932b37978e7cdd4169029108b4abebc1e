"""Clock / time-generator primitives. All tick positions are exact (rational
arithmetic), so there is zero drift no matter how long the clock runs.

* PhaseAccumulator - 32-bit fixed-point DDS accumulator (like hardware NCOs).
* TimeGenerator    - period P (Fraction of samples); tick k at sample ceil(k*P)+offset,
                     which is exactly where its continuous phase wraps. Emits both
                     discrete ticks and continuous phase per block.
* MasterClock      - TimeGenerator at bpm/ppq with beat <-> sample conversions.
* divide/multiply  - derived generators with period P*n or P/n (phase-locked).
* ClockDivider     - streaming divider for arbitrary tick streams.
* EventScheduler   - sample-accurate, stable-ordered event queue for block rendering.
"""
from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, List, Tuple, Union

import numpy as np

Number = Union[int, float, Fraction, str]


def _frac(x: Number) -> Fraction:
    if isinstance(x, Fraction):
        return x
    if isinstance(x, float):
        return Fraction(repr(x))
    return Fraction(x)


class PhaseAccumulator:
    BITS = 32
    M = 1 << 32

    def __init__(self, frequency: float, sample_rate: int, phase: float = 0.0):
        self.sample_rate = int(sample_rate)
        self.set_frequency(frequency)
        self.acc = int(round((phase % 1.0) * self.M)) % self.M

    def set_frequency(self, frequency: float) -> None:
        inc = int(round(frequency / self.sample_rate * self.M))
        if not 0 <= inc < self.M:
            raise ValueError("frequency must be in [0, sample_rate)")
        self.inc = inc

    @property
    def frequency(self) -> float:
        """Actual (quantised) frequency."""
        return self.inc * self.sample_rate / self.M

    def process(self, n: int) -> Tuple[np.ndarray, np.ndarray]:
        """Return (phase in [0,1), wrap flags) for the next n samples."""
        raw = self.acc + self.inc * np.arange(n, dtype=np.int64)
        prev = raw - self.inc
        wraps = np.floor_divide(raw, self.M) != np.floor_divide(prev, self.M)
        phase = (raw % self.M).astype(np.float64) / self.M
        self.acc = (self.acc + self.inc * n) % self.M
        return phase, wraps


@dataclass
class Block:
    start: int
    ticks: np.ndarray          # bool[n]
    phase: np.ndarray          # float[n] in [0,1)
    tick_index: np.ndarray     # int indices k of ticks in this block
    tick_offset: np.ndarray    # sample offsets of those ticks within the block


class TimeGenerator:
    def __init__(self, period_samples: Number, offset: int = 0):
        self.period = _frac(period_samples)
        if self.period <= 0:
            raise ValueError("period must be positive")
        self.offset = int(offset)
        self.pos = 0

    def tick_sample(self, k: int) -> int:
        return math.ceil(k * self.period) + self.offset

    def ticks_between(self, start: int, end: int) -> List[int]:
        """Tick indices k >= 0 with start <= tick_sample(k) < end."""
        if end <= start:
            return []
        P = self.period
        kmin = max(0, math.floor(Fraction(start - self.offset - 1) / P) + 1)
        kmax = math.floor(Fraction(end - self.offset - 1) / P)
        return list(range(kmin, kmax + 1))

    def phase_at(self, samples: np.ndarray) -> np.ndarray:
        a, b = self.period.numerator, self.period.denominator
        s = np.asarray(samples, dtype=np.int64) - self.offset
        return ((s * b) % a).astype(np.float64) / a

    def process(self, n: int) -> Block:
        start = self.pos
        ks = self.ticks_between(start, start + n)
        offs = np.array([self.tick_sample(k) - start for k in ks], dtype=np.int64)
        ticks = np.zeros(n, dtype=bool)
        ticks[offs] = True
        phase = self.phase_at(start + np.arange(n))
        self.pos += n
        return Block(start, ticks, phase, np.array(ks, dtype=np.int64), offs)

    def reset(self, pos: int = 0) -> None:
        self.pos = int(pos)

    def divide(self, n: int) -> "TimeGenerator":
        return TimeGenerator(self.period * int(n), self.offset)

    def multiply(self, n: int) -> "TimeGenerator":
        return TimeGenerator(self.period / int(n), self.offset)

    def frequency_hz(self, sample_rate: int) -> float:
        return float(Fraction(sample_rate) / self.period)


class MasterClock(TimeGenerator):
    def __init__(self, sample_rate: int = 48000, bpm: Number = 120, ppq: int = 24):
        self.sample_rate = int(sample_rate)
        self.bpm = _frac(bpm)
        self.ppq = int(ppq)
        self.samples_per_beat = Fraction(self.sample_rate * 60) / self.bpm
        super().__init__(self.samples_per_beat / self.ppq)

    def beats_to_samples(self, beats: Number) -> int:
        return math.ceil(_frac(beats) * self.samples_per_beat)

    def samples_to_beats(self, samples: int) -> Fraction:
        return Fraction(samples) / self.samples_per_beat

    def beat_generator(self, subdivision: int = 1) -> TimeGenerator:
        """Generator ticking `subdivision` times per beat (4 -> 16th notes)."""
        return TimeGenerator(self.samples_per_beat / subdivision, self.offset)


class ClockDivider:
    """Streaming divider: passes every n-th incoming tick (first tick passes)."""

    def __init__(self, n: int):
        if n < 1:
            raise ValueError("n >= 1")
        self.n = n
        self.count = 0

    def process(self, ticks: np.ndarray) -> np.ndarray:
        ticks = np.asarray(ticks, dtype=bool)
        out = np.zeros_like(ticks)
        idx = np.flatnonzero(ticks)
        ordinal = self.count + np.arange(idx.size)
        out[idx[ordinal % self.n == 0]] = True
        self.count += idx.size
        return out


class EventScheduler:
    def __init__(self):
        self._heap: list = []
        self._seq = itertools.count()

    def schedule(self, sample: int, event: Any) -> None:
        if sample < 0:
            raise ValueError("sample must be >= 0")
        heapq.heappush(self._heap, (int(sample), next(self._seq), event))

    def schedule_beats(self, clock: MasterClock, beats: Number, event: Any) -> int:
        s = clock.beats_to_samples(beats)
        self.schedule(s, event)
        return s

    def pop_block(self, start: int, n: int) -> List[Tuple[int, Any]]:
        """Events with start <= sample < start+n as (offset, event). Late events
        (sample < start) are delivered at offset 0 rather than dropped."""
        out = []
        while self._heap and self._heap[0][0] < start + n:
            s, _, ev = heapq.heappop(self._heap)
            out.append((max(0, s - start), ev))
        return out

    def __len__(self) -> int:
        return len(self._heap)
