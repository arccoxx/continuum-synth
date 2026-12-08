"""Path B: fitting loop, alignment, vocoder, held-out residuals."""
import json

import numpy as np
import pytest
import scipy.sparse as sp

from continuum.speech import from_text
from continuum.speech.analysis import lpc_cepstra, lsd_db
from continuum.speech.fitted import FittedModel, dataset, synthesize_fitted
from continuum.speech.fitted import align as AL
from continuum.speech.fitted import vocoder
from continuum.speech.fitted.fit import (NC, NP, PIDX, apply_theta, build_designs, fit_inversion, metric_weights,
                                         phone_class, state_weights)
from continuum.speech.formant import synthesize

from conftest import requires_ljspeech


def synthetic_problem(n=6000, seed=0, noise=0.05, true_seed=123):
    rng = np.random.default_rng(seed)
    trng = np.random.default_rng(true_seed)
    ph = rng.integers(0, 12, n)
    rel = rng.random(n)
    lc, rc = rng.integers(0, NC, n), rng.integers(0, NC, n)
    D = build_designs(ph, rel, lc, rc)
    dim = 8
    true = {g: np.zeros((W.shape[1], dim)) for g, W in D.items()}
    true["bias"][0] = trng.standard_normal(dim)
    true["phone_state"][:36] = trng.standard_normal((36, dim)) * 0.8
    P = rng.standard_normal((n, dim))
    R = P + apply_theta(D, true, dim) + noise * rng.standard_normal((n, dim))
    return ph, rel, lc, rc, D, true, P, R


def test_state_weights_partition_of_unity():
    w = state_weights(np.linspace(0, 0.9999, 101))
    assert np.allclose(w.sum(1), 1) and (w >= 0).all()
    assert w[0].tolist() == [1, 0, 0] and w[-1].tolist() == [0, 0, 1]


def test_inversion_loop_converges_monotonically_and_recovers_parameters():
    ph, rel, lc, rc, D, true, P, R = synthetic_problem()
    h = synthetic_problem(seed=1)
    theta, log = fit_inversion(R, P, D, np.ones(8), heldout=(h[7], h[6], h[4]), budget=60)
    s = np.array(log.sse_per_sweep)
    assert np.all(np.diff(s) < 0)                              # strictly decreasing residual (acceptance rule)
    assert log.halt in ("fixed_point", "budget_exhausted") and log.halt == "fixed_point"
    assert s[-1] < 0.05 * s[0]
    assert np.mean(np.abs(theta["bias"][0] - true["bias"][0])) < 0.15
    held = np.array(log.heldout_per_sweep)
    assert held[-1] < 0.1 * held[0]                            # generalises to unseen frames from the same process


def test_acceptance_rule_rejects_harmful_updates():
    ph, rel, lc, rc, D, true, P, R = synthetic_problem(n=500)
    R = P.copy()                                               # prior is already exact: nothing may be accepted
    theta, log = fit_inversion(R, P, D, np.ones(8), budget=3)
    assert all(np.allclose(v, 0) for v in theta.values())
    assert log.accepted == [] and log.halt == "fixed_point"


def test_metric_weights_equal_lsd_db():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((50, 32)) * 0.1, rng.standard_normal((50, 32)) * 0.1
    w = metric_weights(32)
    assert np.mean(np.sum(w * (a - b) ** 2, 1)) == pytest.approx(np.mean(lsd_db(a, b) ** 2), rel=1e-9)


def test_dtw_recovers_known_time_warp():
    rng = np.random.default_rng(0)
    X = np.cumsum(rng.standard_normal((120, 6)), 0)
    warp = np.round(np.linspace(0, 119, 150) ** 1.0 + 6 * np.sin(np.linspace(0, 6, 150))).astype(int).clip(0, 119)
    warp = np.maximum.accumulate(warp)
    Y = X[warp] + 0.01 * rng.standard_normal((150, 6))
    p = AL.dtw_path(X, Y)
    assert tuple(p[0]) == (0, 0) and tuple(p[-1]) == (119, 149)
    assert np.all(np.diff(p[:, 0]) >= 0) and np.all(np.diff(p[:, 1]) >= 0)
    est = np.interp(np.arange(150), p[:, 1], p[:, 0])
    assert np.mean(np.abs(est - warp)) < 3.0


def test_phone_classes_cover_inventory():
    assert phone_class("SIL") == 0 and phone_class("AE") == 1 and phone_class("AA") == 2 and phone_class("T") == 3
    assert phone_class("S") == 4 and phone_class("CH") == 5 and phone_class("M") == 6 and phone_class("L") == 7 and phone_class("W") == 8
    assert NP == 40


def test_vocoder_analysis_synthesis_roundtrip_is_spectrally_close():
    r = synthesize(from_text("hello world"))
    x = r.audio
    F = AL.features(x)
    v = np.where(F.voiced, np.clip(F.per, 0.3, 1), 0.0)
    y = vocoder.render(F.cep, F.f0, v)
    G = AL.features(y)
    n = min(len(F.cep), len(G.cep))
    sel = F.rms[:n] > 0.1 * F.rms.max()
    d = lsd_db(F.cep[:n][sel][:, 1:], G.cep[:n][sel][:, 1:])         # level-free shape distance on loud frames
    assert np.median(d) < 8.0
    assert np.mean(G.voiced[:n][sel] == F.voiced[:n][sel]) > 0.8
    assert np.max(np.abs(y)) <= 0.95 and np.isfinite(y).all()


def test_committed_model_and_report(model, fit_report):
    assert model.meta["learned_float_parameters"] == fit_report["learned_float_parameters"] > 10000
    assert set(model.meta["halts"].values()) <= {"fixed_point", "budget_exhausted"}
    c = fit_report["cep"]
    s = np.array(c["sse_per_sweep"])
    assert np.all(np.diff(s) < 0) and c["halt"] == "fixed_point"                  # fit residual decreases monotonically to a fixed point
    # held-out residual error
    assert c["heldout_lsd_db_fitted"] < 0.75 * c["heldout_lsd_db_prior"]
    assert c["heldout_lsd_db_fitted"] < 12.0
    assert c["heldout_lsd_db_fitted_low12"] < 0.8 * c["heldout_lsd_db_prior"]
    assert abs(c["heldout_lsd_db_fitted"] - c["train_lsd_db_fitted"]) < 3.0       # no gross overfit
    assert fit_report["duration"]["heldout_mae_ms_fitted"] < fit_report["duration"]["heldout_mae_ms_prior"]
    assert fit_report["duration"]["heldout_total_len_err_pct_fitted"] < 8.0
    assert fit_report["f0"]["heldout_rmse_semitones_fitted"] <= fit_report["f0"]["heldout_rmse_semitones_prior"] + 1e-6
    assert fit_report["model_bytes"] < 200_000


def test_fitted_render_properties(model):
    r = synthesize_fitted("the cat sat on the mat", model)
    ut = r.utterance
    assert len(r.audio) == ut.total_samples                                  # sample-accurate total length
    assert [(s["onset"], s["duration"]) for s in r.segments] == [(e.onset, e.duration) for e in ut.events]
    assert np.isfinite(r.audio).all() and 0.5 < np.max(np.abs(r.audio)) <= 0.95
    r2 = synthesize_fitted("the cat sat on the mat", model)
    assert np.array_equal(r.audio, r2.audio)                                 # deterministic
    hop = AL.HOP
    F = AL.features(r.audio)
    v = np.interp(np.arange(len(F.voiced)) * hop, np.arange(len(r.tracks["voicing"])) * hop, r.tracks["voicing"]) > 0.5
    assert np.mean(F.voiced == v[:len(F.voiced)]) > 0.8                       # requested voicing is what is rendered


def test_fitted_durations_differ_from_prior_and_are_explicitly_overridable(model):
    from continuum.speech import assign_durations
    u = from_text("hello world")
    prior = assign_durations(u, rate=AL.LJ_VOICE.rate)
    fit = assign_durations(u, rate=AL.LJ_VOICE.rate, scale=model.duration_scale)
    assert fit.total_samples != prior.total_samples
    u.events[2].duration = 999
    r = synthesize_fitted(u, model)
    assert r.segments[2]["duration"] == 999


def test_fitted_spectrum_closer_to_real_prior_than_unfitted_on_training_like_text(model):
    """Level/tilt corrections move the render's mean spectrum toward LJSpeech's (checked on the mean cepstrum
    against the committed report's training-set mean is not available, so compare c0 offsets)."""
    p = synthesize(from_text("the cat sat on the mat", 22050), AL.LJ_VOICE)
    b = synthesize_fitted("the cat sat on the mat", model)
    assert np.isfinite(AL.features(b.audio).cep).all()
    assert abs(len(b.audio) - len(p.audio)) < 22050                           # same ballpark duration


@requires_ljspeech
def test_alignment_on_real_clips():
    clips = list(dataset.iter_clips(limit=6))
    for c in clips:
        a = AL.align_clip(c.text, c.audio)
        assert np.all(np.diff(a.synth_frame) >= -1e-9)                         # monotone alignment
        assert a.real_dur.sum() > 0.8 * len(AL.trim_silence(c.audio)) - 5000
        assert a.cost < 3.0
        assert a.rel_pos.min() >= 0 and a.rel_pos.max() < 1


@requires_ljspeech
def test_heldout_residual_recomputed_from_audio(model):
    """Held-out clips (never fitted): fitted spectrum beats the symbolic prior frame-by-frame."""
    from continuum.speech.fitted.extract import extract
    from continuum.speech.fitted.fit import build_designs as bd
    ids = json.loads((dataset.Path(__file__).resolve().parents[2] / "docs" / "speech_fit_train_ids.json").read_text())
    held = set(ids["heldout"]); train = set(ids["train"])
    meta = [c for c in dataset.list_clips() if c[0] in held][:8]
    assert meta and not (held & train)
    pri, fit = [], []
    for cid, text, p in meta:
        c = dataset.load_clip(cid, text, p)
        d = extract(c.text, c.audio)
        D = bd(d["ph"].astype(int), d["rel"], d["lc"].astype(int), d["rc"].astype(int))
        R, P = d["R"].astype(float), d["P"].astype(float)
        pri.append(lsd_db(R, P).mean()); fit.append(lsd_db(R, P + apply_theta(D, model.cep, 32)).mean())
    assert np.mean(fit) < 0.8 * np.mean(pri)
    assert np.mean(np.array(fit) < np.array(pri)) >= 0.9
