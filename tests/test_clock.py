import math
from fractions import Fraction

import numpy as np
import pytest

from continuum.clock import (ClockDivider, EventScheduler, MasterClock, PhaseAccumulator,
                             TimeGenerator)


def test_phase_accumulator_wraps_and_frequency():
    pa = PhaseAccumulator(1000.0, 48000)
    ph, wr = pa.process(48000)
    assert wr.sum() == round(pa.frequency)      # one wrap per cycle (incl. t=0)
    assert wr[0] and 0 <= ph.min() and ph.max() < 1
    assert abs(pa.frequency - 1000.0) < 48000 / 2 ** 32
    # block-split invariance
    a, b = PhaseAccumulator(440, 44100), PhaseAccumulator(440, 44100)
    p1, w1 = a.process(1000)
    p2a, w2a = b.process(333)
    p2b, w2b = b.process(667)
    assert np.array_equal(p1, np.concatenate([p2a, p2b])) and np.array_equal(w1, np.concatenate([w2a, w2b]))


def test_time_generator_ticks_equal_phase_wraps():
    g = TimeGenerator(Fraction(1001, 7), offset=3)
    blk = g.process(20000)
    s = np.arange(20000)
    cyc = np.floor_divide((s - 3) * 7, 1001)
    wraps = np.zeros(20000, bool)
    wraps[1:] = cyc[1:] != cyc[:-1]
    wraps[3] = True   # tick 0 at the offset
    assert np.array_equal(blk.ticks, wraps)
    assert np.all(blk.phase[blk.ticks] < 7 / 1001 + 1e-12)


def test_block_invariance_and_no_drift():
    clock = MasterClock(44100, bpm="133.7", ppq=24)
    one = clock.process(44100 * 10).ticks
    clock.reset()
    parts = np.concatenate([clock.process(n).ticks for n in [1, 511, 4096, 44100 * 10 - 4608]])
    assert np.array_equal(one, parts)
    # tick 1,000,000 lands exactly at ceil(k * spp): no accumulated drift after hours
    k = 1_000_000
    assert clock.tick_sample(k) == math.ceil(k * Fraction(44100 * 60) / Fraction("133.7") / 24)


def test_divide_multiply():
    clock = MasterClock(48000, 120, ppq=4)
    sixteenth = clock.beat_generator(4)
    assert sixteenth.period == clock.period
    assert sixteenth.multiply(3).divide(3).period == sixteenth.period
    q = sixteenth.divide(4).process(48000 * 2).ticks
    assert q.sum() == 4 and np.flatnonzero(q).tolist() == [0, 24000, 48000, 72000]
    assert clock.beats_to_samples(Fraction(1, 3)) == 8000
    assert clock.samples_to_beats(36000) == Fraction(3, 2)
    assert sixteenth.frequency_hz(48000) == pytest.approx(8.0)


def test_streaming_divider_matches_generator_divide():
    g = TimeGenerator(Fraction(300, 7))
    full = g.divide(5).process(30000).ticks
    g.reset()
    d = ClockDivider(5)
    stream = np.concatenate([d.process(g.process(n).ticks) for n in [7000, 7000, 16000]])
    assert np.array_equal(full, stream)


def test_scheduler_sample_accurate_and_stable():
    clock = MasterClock(48000, 120)
    sch = EventScheduler()
    for i, s in enumerate([700, 5, 700, 1023, 1024, 0]):
        sch.schedule(s, i)
    assert sch.schedule_beats(clock, Fraction(1, 2), "half") == 12000
    b0 = sch.pop_block(0, 1024)
    assert b0 == [(0, 5), (5, 1), (700, 0), (700, 2), (1023, 3)]
    assert sch.pop_block(1024, 1024) == [(0, 4)]
    assert sch.pop_block(20000, 10) == [(0, "half")]    # late event delivered, not dropped
    assert len(sch) == 0
    with pytest.raises(ValueError):
        sch.schedule(-1, None)
