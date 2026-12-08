import numpy as np
import pytest

from continuum.synth import (ADSR, NoteEvent, available_backends, get_backend, read_wav, render_events,
                             saw, sine, square, triangle, time_synthesis_demo, write_wav, phase_from_freq)
from continuum.synth.backend import CUDA_ADDITIVE_KERNEL, Backend, additive_bank_reference


def test_backend_selection_falls_back():
    assert "numpy" in available_backends()
    be = get_backend("cupy")          # no GPU on CI -> numpy, never an exception
    assert be.name in available_backends()
    assert get_backend("numpy").name == "numpy"
    assert "__global__" in CUDA_ADDITIVE_KERNEL and "additive_bank" in CUDA_ADDITIVE_KERNEL
    with pytest.raises(ValueError):
        Backend("opencl")


@pytest.mark.parametrize("name", available_backends())
def test_additive_bank_matches_reference(name):
    be = Backend(name)
    f, a, p = [110, 220.5, 997], [1, 0.5, 0.25], [0, 0.25, 0.1]
    out = be.additive_bank(f, a, p, 4096, 48000, start=12345)
    ref = additive_bank_reference(f, a, p, 4096, 48000, start=12345)
    assert np.max(np.abs(out - ref)) < 1e-5


def test_oscillators():
    ph = phase_from_freq(100, 4800, 48000)
    for osc in (sine, triangle):
        y = osc(ph)
        assert y.max() <= 1 + 1e-9 and y.min() >= -1 - 1e-9
    assert abs(np.mean(saw(ph, 100 / 48000))) < 1e-2
    assert abs(np.mean(square(ph, 100 / 48000))) < 1e-2
    assert sine([0.25])[0] == pytest.approx(1.0)


def test_adsr_sample_accurate():
    env = ADSR(0.01, 0.02, 0.5, 0.01).render(1000, 1000)
    a, d, r = 10, 20, 10
    assert env.size == 1000 + r
    assert env[a - 1] == pytest.approx(1.0)
    assert env[a + d - 1] == pytest.approx(0.5)
    assert np.all(env[a + d:1000] == 0.5)
    assert env[-1] == 0.0
    assert np.all(np.diff(env[:a]) > 0)


def test_render_and_wav(tmp_path):
    sr = 8000
    ev = [NoteEvent(100, 400, 440, 0.5), NoteEvent(300, 200, 220, 0.5, wave="saw"),
          NoteEvent(0, 100, 100, 0.5, partials=[(1, 1.0), (2, 0.5)])]
    y = render_events(ev, 2000, sr, block=128)
    assert y.shape == (2000,) and np.any(y[100:500] != 0)
    p = write_wav(str(tmp_path / "t.wav"), y, sr)
    z, sr2 = read_wav(p)
    assert sr2 == sr and z.size == 2000 and np.max(np.abs(z)) == pytest.approx(0.89, abs=1e-3)


def test_time_synthesis_demo():
    y, info = time_synthesis_demo(sample_rate=8000, seconds=2.0, bpm=120)
    assert y.size == 16000 and np.isfinite(y).all() and np.max(np.abs(y)) > 0
    assert info["sixteenths"] == 16 and info["bass"] == 4 and info["pattern_roundtrip"]
