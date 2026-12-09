"""The cross-repo link: continuum signals driving the pure-symbolic-lm reservoir."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from continuum.core import Codec
from continuum.reservoir import drive, make_stream, ridge_classify, run_task
from continuum.reservoir.waveform_task import ALPHABET, SEGMENT

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "docs" / "reservoir_benchmark.json"

# pslm needs Python >= 3.11, so on 3.10 it cannot be installed and these are skipped.
# On 3.11+ a missing pslm is a failure, not a skip: the link is the point of the test.
needs_pslm = pytest.mark.skipif(sys.version_info < (3, 11), reason="pslm requires Python >= 3.11")


def test_stream_is_balanced_and_deterministic():
    sig, lab = make_stream(5, 8)
    assert sig.shape == lab.shape == (8 * SEGMENT,)
    assert np.bincount(lab).tolist() == [2 * SEGMENT] * 4
    again, lab2 = make_stream(5, 8)
    assert np.array_equal(sig, again) and np.array_equal(lab, lab2)
    other, _ = make_stream(6, 8)
    assert not np.array_equal(sig, other)
    with pytest.raises(ValueError):
        make_stream(0, 6)


def test_delay_line_columns_are_delays():
    x = np.arange(1.0, 7.0)
    d = drive.delay_line_states(x, 3)
    assert d[:, 0].tolist() == [1, 2, 3, 4, 5, 6]
    assert d[:, 1].tolist() == [0, 1, 2, 3, 4, 5]
    assert d[:, 2].tolist() == [0, 0, 1, 2, 3, 4]


def test_ridge_readout_separates_a_linear_problem():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 400)
    x = np.eye(4)[y] + rng.normal(0, 0.05, (400, 4))
    assert np.mean(ridge_classify(x[:300], y[:300], x[300:]) == y[300:]) == 1.0


def test_textbook_esn_forgets_its_start_and_beats_chance():
    result = run_task(seed=0, include_pslm=False)
    assert result["esn_forgetting"][1] > 0.1
    assert result["esn_forgetting"][1000] < 1e-9
    assert result["textbook_esn"] > 0.6
    assert result["textbook_esn"] > result["delay_line_squared"] > result["delay_line"]


@needs_pslm
def test_the_reservoir_is_imported_from_pure_symbolic_lm():
    assert drive.PSLM_AVAILABLE, "install the pinned link: pip install -e '.[link]'"
    res = drive.pslm_reservoir(48, 0)
    assert type(res).__module__ == "pslm.reservoir.substrate"
    assert res.learned_parameters() == 0
    assert res.sha256() == drive.pslm_reservoir(48, 0).sha256()
    assert res.sha256() != drive.pslm_reservoir(48, 1).sha256()


@needs_pslm
def test_signal_goes_through_the_codec_into_the_reservoir():
    sig, _ = make_stream(3, 4)
    symbols = Codec(ALPHABET, 1).discretize(sig)
    states = drive.pslm_states(symbols, 48, 0)
    assert states.shape == (sig.size, 48)
    assert np.all(np.abs(states) <= 1.0)
    assert np.array_equal(states, drive.pslm_states(symbols, 48, 0))
    assert len({tuple(row) for row in states[:50]}) > 1


@needs_pslm
def test_pinned_pslm_reservoir_never_forgets_its_start():
    """A measurement, kept as a test. If pslm is repinned to a reservoir with
    fading memory this fails, and docs/RESERVOIR_LINK.md must be rewritten."""
    symbols = Codec(ALPHABET, 1).discretize(make_stream(2000, 60)[0])
    curve = drive.forgetting_curve_pslm(symbols, 48, 0)
    assert curve[1] == 48
    assert curve[1000] >= 40


@needs_pslm
def test_logged_benchmark_reproduces_for_seed_zero():
    report = json.loads(REPORT.read_text(encoding="utf-8"))
    assert report["seeds"][0] == 0 and len(report["pslm_commit"]) == 40
    assert report["pslm_reservoir_sha256"] == drive.pslm_reservoir(48, 0).sha256()
    logged = report["runs"][0]
    fresh = run_task(seed=0)
    # The integer reservoir is exact. The float methods get a small tolerance for BLAS differences.
    assert fresh["pslm_forgetting"] == {int(k): v for k, v in logged["pslm_forgetting"].items()}
    assert fresh["pslm_v2_forgetting"] == {int(k): v for k, v in logged["pslm_v2_forgetting"].items()}
    assert report["pslm_reservoir_v2_sha256"] == drive.pslm_v2_reservoir(48, 0).sha256()
    for method in ("pslm_reservoir", "pslm_reservoir_v2", "textbook_esn", "delay_line", "delay_line_squared"):
        assert abs(fresh[method] - logged[method]) < 0.02, method
    assert abs(fresh["pslm_reservoir"] - 0.25) < 0.03
    assert fresh["pslm_reservoir_v2"] > 0.8


@needs_pslm
def test_version_2_is_imported_forgets_its_start_and_reads_levels_as_numbers():
    res = drive.pslm_v2_reservoir(48, 0)
    assert type(res).__module__ == "pslm.reservoir.substrate_v2"
    assert res.learned_parameters() == 0
    # Codec levels (2k+1)/K - 1 in fixed point: evenly spaced, symmetric, inside [-4096, 4096].
    fixed = drive.level_to_fixed(range(ALPHABET), ALPHABET)
    assert fixed == sorted(fixed) and fixed[0] == -fixed[-1] and abs(fixed[0]) < 4096
    assert len({b - a for a, b in zip(fixed, fixed[1:])}) == 1
    symbols = Codec(ALPHABET, 1).discretize(make_stream(2000, 60)[0])
    curve = drive.forgetting_curve_pslm_v2(symbols, ALPHABET, 48, 0)
    assert curve[1] > 1000          # the two starts begin far apart
    assert curve[100] <= 2          # and agree to within 2 counts in 4096
    assert curve[1000] <= 2
    states = drive.pslm_v2_states(symbols[:300], ALPHABET, 48, 0)
    assert states.shape == (300, 48) and np.all(np.abs(states) <= 1.0)
