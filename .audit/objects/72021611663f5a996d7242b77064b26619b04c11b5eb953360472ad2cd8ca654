"""Clock-driven time-synthesis render + WAV I/O (stdlib `wave`, no extra deps)."""
from __future__ import annotations

import wave
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..clock import MasterClock, ClockDivider, EventScheduler, TimeGenerator
from ..core import Codec, DualObject
from .backend import Backend, get_backend
from .envelopes import ADSR
from .oscillators import phase_from_freq, saw, sine, square, triangle, noise

WAVES = {"sine": lambda p, dt: sine(p), "saw": saw, "square": square,
         "triangle": lambda p, dt: triangle(p)}


@dataclass
class NoteEvent:
    start: int                 # sample
    duration: int              # gate length in samples
    freq: float
    amp: float = 0.3
    wave: str = "sine"
    env: ADSR = field(default_factory=ADSR)
    partials: Optional[List[tuple]] = None   # [(ratio, amp)] for additive voices (GPU bank)
    noise: float = 0.0          # noise mix for consonant-like bursts
    seed: int = 0


def render_events(events: List[NoteEvent], n_samples: int, sample_rate: int,
                  backend: Optional[Backend] = None, block: int = 512) -> np.ndarray:
    """Render events into a mono buffer. Events are delivered by the sample-accurate
    EventScheduler in blocks (as a real-time engine would)."""
    be = backend or get_backend()
    out = np.zeros(n_samples, dtype=np.float64)
    sched = EventScheduler()
    for ev in events:
        sched.schedule(ev.start, ev)
    for start in range(0, n_samples, block):
        for off, ev in sched.pop_block(start, block):
            s0 = start + off
            env = ev.env.render(ev.duration, sample_rate)
            n = min(env.size, n_samples - s0)
            if n <= 0:
                continue
            env = env[:n]
            if ev.partials:
                fr = [ev.freq * r for r, _ in ev.partials]
                am = [a for _, a in ev.partials]
                sig = be.additive_bank(fr, am, np.zeros(len(fr)), n, sample_rate).astype(np.float64)
            else:
                dt = ev.freq / sample_rate
                sig = WAVES[ev.wave](phase_from_freq(ev.freq, n, sample_rate), dt)
            if ev.noise:
                sig = (1 - ev.noise) * sig + ev.noise * noise(n, ev.seed)
            out[s0:s0 + n] += ev.amp * env * sig
    return out


def write_wav(path: str, audio: np.ndarray, sample_rate: int, normalize: bool = True) -> str:
    x = np.asarray(audio, dtype=np.float64)
    if normalize and x.size and np.max(np.abs(x)) > 0:
        x = 0.89 * x / np.max(np.abs(x))
    pcm = (np.clip(x, -1, 1) * 32767).astype("<i2")
    with wave.open(path, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(int(sample_rate))
        w.writeframes(pcm.tobytes())
    return path


def read_wav(path: str):
    with wave.open(path, "rb") as w:
        sr = w.getframerate()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    return data.astype(np.float64) / 32767, sr


MINOR_PENT = [0, 3, 5, 7, 10]


def time_synthesis_demo(sample_rate: int = 44100, seconds: float = 4.0, bpm: float = 120,
                        pattern=(0, 2, 4, 1, 3, 0, 4, 2), backend: Optional[Backend] = None):
    """A pattern lives as a DualObject (symbols <-> control signal). The synth reads
    it *through* the interface (discretize of the signal), clocks it with a 16th-note
    generator derived from the master clock, divides that for a bass line, and uses
    the continuous bar phase as a slow amplitude/brightness modulator.
    Returns (audio, info)."""
    n = int(round(seconds * sample_rate))
    clock = MasterClock(sample_rate, bpm, ppq=24)
    sixteenth = clock.beat_generator(4)
    blk = sixteenth.process(n)
    pat = DualObject.from_symbols(list(pattern), Codec(len(MINOR_PENT), samples_per_symbol=16))
    steps = pat.codec.discretize(pat.signal)          # read pattern via the interface
    bass_ticks = ClockDivider(4).process(blk.ticks)
    bar = TimeGenerator(clock.samples_per_beat * 4).phase_at(np.arange(n))  # continuous bar phase
    step_len = int(sixteenth.period)
    events: List[NoteEvent] = []
    for i, off in zip(blk.tick_index, blk.tick_offset):
        deg = MINOR_PENT[int(steps[i % steps.size])]
        f = 220.0 * 2 ** (deg / 12) * (2 if (i // 8) % 2 else 1)
        bright = 0.5 + 0.5 * bar[off]
        events.append(NoteEvent(int(off), int(step_len * 0.6), f, 0.25,
                                partials=[(1, 1.0), (2, 0.5 * bright), (3, 0.3 * bright), (4, 0.15 * bright)],
                                env=ADSR(0.003, 0.06, 0.4, 0.08)))
    for off in np.flatnonzero(bass_ticks):
        events.append(NoteEvent(int(off), step_len * 3, 55.0, 0.35, wave="saw",
                                env=ADSR(0.005, 0.15, 0.5, 0.1)))
    audio = render_events(events, n, sample_rate, backend)
    info = {"events": len(events), "sixteenths": int(blk.ticks.sum()), "bass": int(bass_ticks.sum()),
            "pattern_roundtrip": bool(np.array_equal(steps, np.asarray(pattern)))}
    return audio, info
