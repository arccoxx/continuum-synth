#!/usr/bin/env python3
"""Benchmark both speech paths: latency (RTF), formant accuracy, ASR WER, spectral distance to held-out LJSpeech audio.
Writes docs/speech_benchmark.json.  ASR parts are skipped when faster-whisper / vosk are missing."""
import json, platform, sys, time, os
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from continuum.speech import asr, from_text, PhonemeEvent, Utterance
from continuum.speech.analysis import lpc_formants, lsd_db
from continuum.speech.fitted import FittedModel, dataset, synthesize_fitted
from continuum.speech.fitted import align as AL
from continuum.speech.formant import Voice, synthesize
from continuum.speech.formant import table as T

DEMO = "time is a river of sound and letters are particles of light"
FRESH = ["the old man walked slowly down the road", "she wanted to buy some bread and milk", "there were many people in the room",
         "the water was cold and very clear", "he said that it would be done by morning", "the book was written a long time ago",
         "they found the key under the stone", "this was the first time that we met", "a small boat crossed the wide river",
         "the light from the window fell on the floor", "nobody knew where the letter had gone", "the doctor came to see him in the evening",
         "we have seen the same thing many times before", "the road led through a dark forest", "my brother works in a large city",
         "the news came as a great surprise to all", "she put the paper on the table", "the sound of the bell filled the air",
         "he looked at the sky and began to walk", "the first part of the story is quite short"]


def rtf(fn, texts, reps=2):
    fn(texts[0])
    t, d = 0.0, 0.0
    for _ in range(reps):
        for s in texts:
            t0 = time.perf_counter(); r = fn(s); t += time.perf_counter() - t0; d += len(r.audio) / r.sample_rate
    return t / d


def vowel_formant_error(voice):
    sr = 22050; ms = lambda m: int(m * sr / 1000); errs = []
    for v in ["IY", "IH", "EH", "AE", "AA", "AO", "UH", "UW", "AH"]:
        u = Utterance(sr, ["x"], [PhonemeEvent("SIL", duration=ms(100)), PhonemeEvent(v, 1, 0, duration=ms(400)), PhonemeEvent("SIL", duration=ms(100))])
        r = synthesize(u, voice)
        f, _ = lpc_formants(r.audio[ms(250):ms(350)], sr)
        tgt = np.array(T.VOWELS[v][0]) * voice.formant_scale
        errs.append(np.abs(f[:3] - tgt) / tgt * 100)
    return np.array(errs)


def main():
    rep = {"host": {"python": platform.python_version(), "cpu_count": os.cpu_count(), "machine": platform.machine()}}
    model = FittedModel.load()
    A = lambda s: synthesize(from_text(s))
    B = lambda s: synthesize_fitted(s, model)
    Aprior = lambda s: synthesize(from_text(s), AL.LJ_VOICE)
    texts = [DEMO] + FRESH[:6]
    rep["latency"] = {"A_rtf": rtf(A, texts), "B_rtf": rtf(B, texts), "A_prior_rtf": rtf(Aprior, texts),
                      "note": "wall-clock render time / audio duration, single process, numpy/scipy on CPU, model already loaded"}
    e = vowel_formant_error(Voice(declination=0, accent=0, final_fall=0, f0_mean=110))
    rep["formant_error_pct"] = {"mean_F1": float(e[:, 0].mean()), "mean_F2": float(e[:, 1].mean()), "mean_F3": float(e[:, 2].mean()), "max": float(e.max())}
    # held-out LJ clips with real audio
    ids = json.loads((ROOT / "docs" / "speech_fit_train_ids.json").read_text())["heldout"]
    meta = {c[0]: c for c in dataset.list_clips()} if dataset.available() else {}
    S, AUD = [], []
    for i in ids:
        if i in meta:
            cid, text, p = meta[i]
            if 4 <= len(text.split()) <= 11 and not any(ch in text for ch in '"();:'):
                S.append(text); AUD.append(dataset.load_clip(cid, text, p).audio)
        if len(S) >= 25:
            break
    rep["heldout_sentences"] = len(S)
    def spec_dist(fn):
        out, out_shape = [], []
        for s, a in zip(S, AUD):
            r = fn(s)
            Fs = AL.features(r.audio); Fr = AL.features(AL.trim_silence(a))
            Fs2 = AL.features(AL.trim_silence(r.audio, db=-50))
            p = AL.dtw_path(AL.dtw_features(Fs2), AL.dtw_features(Fr))
            d = lsd_db(Fs2.cep[p[:, 0]], Fr.cep[p[:, 1]]); out.append(d.mean())
            dd = Fs2.cep[p[:, 0], 1:] - Fr.cep[p[:, 1], 1:]; out_shape.append(np.mean((20 / np.log(10)) * np.sqrt(2 * np.sum(dd ** 2, 1))))
        return float(np.mean(out)), float(np.mean(out_shape))
    if S:
        rep["spectral_distance_db_vs_heldout_real_dtw"] = {k: dict(zip(("full_lsd", "shape_lsd"), spec_dist(f))) for k, f in
                                                           [("A", A), ("A_prior_LJvoice", Aprior), ("B", B)]}
    if asr.whisper_available():
        def wer_set(fn, texts):
            return [asr.wer(s, asr.transcribe_whisper(fn(s).audio, 22050)) for s in texts]
        w = {}
        if S:
            w["heldout_real_audio"] = float(np.mean([asr.wer(s, asr.transcribe_whisper(a, 22050)) for s, a in zip(S, AUD)]))
            for k, f in [("A", A), ("A_prior_LJvoice", Aprior), ("B", B)]:
                w[f"heldout_{k}"] = float(np.mean(wer_set(f, S)))
        for k, f in [("A", A), ("A_prior_LJvoice", Aprior), ("B", B)]:
            w[f"fresh_{k}"] = float(np.mean(wer_set(f, FRESH)))
        w["demo_sentence"] = {k: asr.transcribe_whisper(f(DEMO).audio, 22050) for k, f in [("A", A), ("B", B)]}
        w["demo_sentence_wer"] = {k: asr.wer(DEMO, v) for k, v in w["demo_sentence"].items()}
        w["model"] = "faster-whisper tiny.en int8 (CPU), WER capped at 1.0 per utterance, lower-cased punctuation-free"
        rep["asr_whisper"] = w
    if asr.available():
        rep["asr_vosk_small"] = {"fresh_A": float(np.mean([asr.wer(s, asr.transcribe(A(s).audio, 22050)) for s in FRESH])),
                                 "fresh_B": float(np.mean([asr.wer(s, asr.transcribe(B(s).audio, 22050)) for s in FRESH]))}
        if S:
            rep["asr_vosk_small"]["heldout_real_audio"] = float(np.mean([asr.wer(s, asr.transcribe(a, 22050)) for s, a in zip(S, AUD)]))
    (ROOT / "docs" / "speech_benchmark.json").write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
