#!/usr/bin/env python3
"""Fit Path B on cached aligned frames (tools/build_speech_frames.py) and write
continuum/speech/fitted/ljspeech_fit.npz + docs/speech_fit_report.json."""
import json, sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from continuum.speech.analysis import lsd_db
from continuum.speech.fitted.fit import (NP, PHONES, apply_theta, build_designs, fit_inversion, metric_weights)
from continuum.speech.fitted.model import DEFAULT_PATH, FittedModel
from continuum.speech.fitted.synth import f0_features

CACHE = Path("/workspace/speech-data/cache")


def load(name):
    z = np.load(CACHE / f"{name}.npz")
    return {k: z[k] for k in z.files}


def cep_designs(S, sel):
    return build_designs(S["ph"][sel].astype(int), S["rel"][sel], S["lc"][sel].astype(int), S["rc"][sel].astype(int))


def dur_designs(S, m):
    n = int(m.sum()); rows = np.arange(n)
    ph = S["e_ph"][m].astype(int); st = S["e_st"][m].astype(int)
    D = {"bias": sp.csr_matrix((np.ones(n), (rows, np.zeros(n, int))), shape=(n, 1)),
         "phone": sp.csr_matrix((np.ones(n), (rows, ph)), shape=(n, NP))}
    ok = st >= 0
    D["stress"] = sp.csr_matrix((np.ones(ok.sum()), (rows[ok], st[ok])), shape=(n, 3))
    return D


def main():
    t0 = time.time()
    TR, HE = load("train"), load("held")
    rep = {"n_train_frames": int(len(TR["ph"])), "n_held_frames": int(len(HE["ph"])),
           "n_train_clips": int(TR["cost"].shape[0]), "n_held_clips": int(HE["cost"].shape[0])}
    sub = np.arange(len(TR["ph"])) % 2 == 0          # adjacent 5 ms frames are strongly correlated
    subh = np.arange(len(HE["ph"])) % 2 == 0
    dim = TR["R"].shape[1]; w = metric_weights(dim)
    Dt, Dh = cep_designs(TR, sub), cep_designs(HE, subh)
    Rt, Pt = TR["R"][sub].astype(np.float64), TR["P"][sub].astype(np.float64)
    Rh, Ph = HE["R"][subh].astype(np.float64), HE["P"][subh].astype(np.float64)
    theta, log = fit_inversion(Rt, Pt, Dt, w, heldout=(Rh, Ph, Dh), budget=40, verbose=True)
    # held-out evaluation on ALL held-out frames
    Dh_all = cep_designs(HE, slice(None))
    Rh_all, Ph_all = HE["R"].astype(np.float64), HE["P"].astype(np.float64)
    fitted = Ph_all + apply_theta(Dh_all, theta, dim)
    lsd_prior, lsd_fit = lsd_db(Rh_all, Ph_all), lsd_db(Rh_all, fitted)
    rep["cep"] = {"sse_per_sweep": log.sse_per_sweep, "heldout_per_sweep": log.heldout_per_sweep, "halt": log.halt,
                  "sweeps": log.sweeps, "rejected": log.rejected,
                  "heldout_lsd_db_prior": float(lsd_prior.mean()), "heldout_lsd_db_fitted": float(lsd_fit.mean()),
                  "heldout_lsd_db_median_prior": float(np.median(lsd_prior)), "heldout_lsd_db_median_fitted": float(np.median(lsd_fit)),
                  "train_lsd_db_fitted": float(np.sqrt(log.sse_per_sweep[-1])), "train_lsd_db_prior": float(np.sqrt(log.sse_per_sweep[0]))}
    # level-free shape distance (c1..c31) too
    def shape(a, b):
        d = a[:, 1:] - b[:, 1:]
        return float(np.mean((20 / np.log(10)) * np.sqrt(2 * np.sum(d * d, 1))))
    f12 = Ph_all.copy(); f12[:, :12] = fitted[:, :12]
    rep["cep"]["heldout_lsd_db_fitted_low12"] = float(lsd_db(Rh_all, f12).mean())
    rep["cep"]["heldout_shape_lsd_db_prior"] = shape(Rh_all, Ph_all)
    rep["cep"]["heldout_shape_lsd_db_fitted"] = shape(Rh_all, fitted)
    print("cep done", round(time.time() - t0), rep["cep"]["heldout_lsd_db_prior"], "->", rep["cep"]["heldout_lsd_db_fitted"], flush=True)

    # voicing strength
    Vt, Vp = TR["vr"][sub][:, None].astype(np.float64), TR["vp"][sub][:, None].astype(np.float64)
    vth, vlog = fit_inversion(Vt, Vp, Dt, np.ones(1), heldout=(HE["vr"][subh][:, None].astype(np.float64), HE["vp"][subh][:, None].astype(np.float64), Dh), budget=25)
    vh = np.clip(HE["vp"] + apply_theta(Dh_all, vth, 1)[:, 0], 0, 1)
    rep["voicing"] = {"sse_per_sweep": vlog.sse_per_sweep, "halt": vlog.halt,
                      "heldout_mae_prior": float(np.mean(np.abs(HE["vr"] - HE["vp"]))), "heldout_mae_fitted": float(np.mean(np.abs(HE["vr"] - vh))),
                      "heldout_vuv_acc_prior": float(np.mean((HE["vp"] > 0.5) == (HE["vr"] > 0.5))),
                      "heldout_vuv_acc_fitted": float(np.mean((vh > 0.5) == (HE["vr"] > 0.5)))}
    # durations
    mt, mh = TR["e_ok"], HE["e_ok"]
    Dd, Ddh = dur_designs(TR, mt), dur_designs(HE, mh)
    lam_d = {"bias": 1.0, "phone": 4.0, "stress": 4.0}
    dth, dlog = fit_inversion(TR["e_ldr"][mt][:, None].astype(np.float64), TR["e_ldp"][mt][:, None].astype(np.float64), Dd, np.ones(1), lambdas=lam_d,
                              heldout=(HE["e_ldr"][mh][:, None].astype(np.float64), HE["e_ldp"][mh][:, None].astype(np.float64), Ddh), budget=30)
    hp = np.exp(HE["e_ldp"][mh]); hr = np.exp(HE["e_ldr"][mh])
    hf = np.exp(HE["e_ldp"][mh] + apply_theta(Ddh, dth, 1)[:, 0])
    rep["duration"] = {"sse_per_sweep": dlog.sse_per_sweep, "halt": dlog.halt,
                       "heldout_mae_ms_prior": float(np.mean(np.abs(hp - hr)) / 22.05), "heldout_mae_ms_fitted": float(np.mean(np.abs(hf - hr)) / 22.05),
                       "heldout_total_len_err_pct_prior": float(abs(hp.sum() - hr.sum()) / hr.sum() * 100),
                       "heldout_total_len_err_pct_fitted": float(abs(hf.sum() - hr.sum()) / hr.sum() * 100),
                       "caveat": "targets are DTW-aligned durations, which are biased toward the prior durations"}
    # f0
    def f0_rows(S):
        m = np.isfinite(S["lf_real"])
        return m
    mf, mfh = f0_rows(TR), f0_rows(HE)
    Df = f0_features(TR["pos"][mf], TR["st"][mf].astype(int), TR["ph"][mf].astype(int))
    Dfh = f0_features(HE["pos"][mfh], HE["st"][mfh].astype(int), HE["ph"][mfh].astype(int))
    lam_f = {"bias": 1.0, "slope": 1.0, "final": 1.0, "phone": 20.0, "stress": 5.0}
    fth, flog = fit_inversion(TR["lf_real"][mf][:, None].astype(np.float64), TR["lf_prior"][mf][:, None].astype(np.float64), Df, np.ones(1), lambdas=lam_f,
                              heldout=(HE["lf_real"][mfh][:, None].astype(np.float64), HE["lf_prior"][mfh][:, None].astype(np.float64), Dfh), budget=30)
    semi = 12 / np.log(2)
    e_p = (HE["lf_real"][mfh] - HE["lf_prior"][mfh]) * semi
    e_f = (HE["lf_real"][mfh] - HE["lf_prior"][mfh] - apply_theta(Dfh, fth, 1)[:, 0]) * semi
    rep["f0"] = {"sse_per_sweep": flog.sse_per_sweep, "halt": flog.halt,
                 "heldout_rmse_semitones_prior": float(np.sqrt(np.mean(e_p ** 2))), "heldout_rmse_semitones_fitted": float(np.sqrt(np.mean(e_f ** 2))),
                 "note": "residual includes the speaker's within-utterance variation that text cannot predict"}
    model = FittedModel(theta, vth, dth, fth, meta={
        "dataset": "LJSpeech-1.1 subset (public domain)", "n_train_clips": rep["n_train_clips"], "n_held_clips": rep["n_held_clips"],
        "train_clip_ids": json.loads((CACHE / "train_ids.json").read_text()), "halts": {"cep": log.halt, "voicing": vlog.halt, "duration": dlog.halt, "f0": flog.halt},
        "learned_float_parameters": int(sum(v.size for d in (theta, vth, dth, fth) for v in d.values()))})
    path = model.save()
    rep["model_path"] = str(path.relative_to(ROOT)); rep["model_bytes"] = path.stat().st_size
    rep["learned_float_parameters"] = model.meta["learned_float_parameters"]
    rep["train_clip_ids_file"] = "docs/speech_fit_train_ids.json"; rep["fit_seconds"] = round(time.time() - t0, 1)
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "speech_fit_train_ids.json").write_text(json.dumps({"train": json.loads((CACHE / "train_ids.json").read_text()), "heldout": json.loads((CACHE / "held_ids.json").read_text())}))
    (ROOT / "docs" / "speech_fit_report.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps({k: rep[k] for k in ("cep", "voicing", "duration", "f0")}, indent=1)[:3500])


if __name__ == "__main__":
    main()
