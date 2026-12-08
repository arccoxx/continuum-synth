# Speech rendering: Path A (formant) vs Path B (fitted), measured

Branch `feat/speech-rendering-two-paths`. Numbers come from `docs/speech_benchmark.json` (`tools/bench_speech.py`),
`docs/speech_fit_report.json` (`tools/fit_speech.py`) and `pytest tests/speech`. CPU: 8-core x86-64 box, Python 3.13, numpy/scipy, one process.
Demo sentence: *"time is a river of sound and letters are particles of light"* →
`demo-output/speech_path_a_formant.wav`, `demo-output/speech_path_b_fitted.wav` (22.05 kHz, 16-bit mono).

## Pipelines

```
PATH A  (deterministic, no data)
 text ─► CMUdict phonemes+stress ─► Utterance ─► Klatt duration rules ─► targets+loci+coarticulation (2.5 ms frames)
      ─► glottal source / aspiration / frication / bursts ─► nasal pole-zero ─► cascade F1..F5 + parallel bank ─► WAV

PATH B  (fitted to LJSpeech subset)
 text ─► CMUdict phonemes+stress ─► Utterance ─► fitted duration scale (phone × stress) ─► PATH A render (LJ-like voice) = symbolic prior
      ─► analysis: 32 LPC-cepstra / 5 ms ─► + θ[phone-state, left/right context class, bias] (c0–c11)  (+ voicing θ, f0 θ)
      ─► min-phase LPC-cepstral vocoder (pulse+noise excitation, OLA) ─► WAV

FITTING (Path B, offline)
 LJSpeech clip ─► trim ─► render prior (default durations) ─► DTW(prior frames, real frames)  = approximate phoneme alignment
      ─► frames (real cep, prior cep, phone, rel. position, context)
      ─► residual error inversion:  r = real − (prior + Σθ);  θ_g += η·Wᵀr/(diag(WᵀW)+λ_g) ; keep only if SSE strictly drops ;
         sweep groups until fixed point / budget
```

## Fitting loop and the pure-symbolic-LM repo

`arccoxx/pure-symbolic-lm` is public. Its fitting loop (`pslm/selfsup/residual.py`, `fit.py`, `docs/SELF_SUPERVISED.md`) computes a signed
residual per position, accepts a change only if the integer miss count strictly falls, and halts on `fixed_point` or `budget_exhausted`.
`continuum/speech/fitted/fit.py` mirrors that control flow (strict-decrease acceptance, same halt names, per-group adjustments, a held-out
reserve that is monitored but never fitted). It differs in kind: targets are continuous, adjustments are ridge-shrunk float vectors (27,842
learned floats; PSL has zero), and the "inversion" is the closed-form model inverse of each additive group instead of a count-table majority.

## Dataset

LJ Speech 1.1 (public domain). Streamed the first 260 MB of the 2.6 GB archive → 1,238 clips (347 MB on disk); 1,038 usable;
**634 clips (63 min) fitted, 96 clips (9 min) held out**, 230 MB of WAV used. Alignment is approximate (CMUdict + duration-rule prior + DTW);
no forced aligner was installable (no C++ compiler on the box). See `docs/DATASETS.md`.

## Accuracy

| metric | Path A | Path B | notes |
|---|---|---|---|
| Measured vowel formant error (LPC on rendered steady vowels, 9 vowels) | F1 1.5 %, F2 0.6 %, F3 0.6 % (max 3.8 %) | n/a (corrected spectrum, not parametric) | tolerance in tests 10/6/6 % |
| Voiced/unvoiced agreement with phoneme classes (segment interiors) | > 85 % (test) | rendered voicing matches requested > 80 % (test) | |
| Duration | sample-exact vs schema | sample-exact vs schema | durations themselves differ, below |
| **Held-out frame LSD vs real (aligned), dB** — full spectrum incl. level | 16.6 (the prior) | **10.9** (c0–c31 corrections); 11.0 using only c0–c11 (rendered config) | 96 held-out clips, 109k frames; train 12.0 → mild gap, no gross overfit |
| Held-out shape-only LSD (c1–c31), dB | 8.9 | 6.8 (full corrections) | |
| Held-out duration MAE per phoneme / total-length error | 37.4 ms / 19.9 % | 27.8 ms / 4.9 % | targets are DTW durations, biased toward the prior → optimistic |
| Held-out f0 RMSE (semitones) | 6.15 | 6.02 | f0 barely predictable from text; includes tracker octave errors |
| Voicing-strength fit | V/UV acc. 86.4 % | 85.9 % | **no gain**; fitted voicing is not better than the rule |
| **Rendered audio vs real held-out audio, DTW-aligned LSD (25 sentences), dB** | full 17.6 / shape 9.07 | full **14.4** / shape 9.02 | A with the LJ-like prior voice: 16.3 / 8.93 |
| Fit-loop convergence | n/a | 6 sweeps, SSE 332.2 → 145.7 → 143.8 → … 143.5, strictly decreasing, halt `fixed_point`; 0 rejected updates | duration/f0/voicing loops also `fixed_point` |
| **ASR WER, faster-whisper tiny.en** — 20 fresh sentences (text only) | **0.33** | 0.44 | WER capped at 1/utterance |
| ASR WER — 25 held-out LJ sentences | 0.55 | **0.50** | real recordings of the same sentences: 0.08 |
| ASR WER — demo sentence | 0.75 ("i miss a river of sound and liquor sound clock and sounds like it") | 1.00 ("try to miss a riverboat sound with a black or a sand plant to fill some light") | hardest sentence in the set |
| ASR WER, Vosk small (20 fresh) | 0.83 | 0.81 | real speech 0.07; the small Vosk model is brittle on synthetic voices |
| Path B's own prior (Path A in the LJ-like voice, unfitted) | 0.57 fresh / 0.74 held-out | — | so the fit improved WER over its prior (0.57→0.44, 0.74→0.50) |

Whisper numbers move by about ±0.05 between runs (CPU int8, 20–25 sentences); treat A-vs-B differences below ~0.1 as a tie.
Earlier single runs on the held-out sentences: B with all 32 corrections 0.53, only c0–c3 0.58, c0–c11 0.44 (now 0.50), correction
strength 0.5 → 0.45; that is why the default applies c0–c11 only. This was chosen on those same 25 sentences (a mild selection effect); the
20-sentence "fresh" set was not used for any choice. Path A's own constants were tuned on 18 other sentences and on LJ aligned levels.

## Latency (CPU, real-time factor = render time / audio time, model loaded)

| | Path A | Path B |
|---|---|---|
| RTF (7 sentences, mean) | **0.036** (27× real time) | **0.068** (15× real time) |
| demo sentence | 0.37 s for 5.04 s audio (first call, incl. imports warm-up) | 0.25 s for 3.67 s audio |
| model size | 0 (rules) | 96 KB, 27,842 floats |
| fitting cost | none | alignment+features 102 s for 730 clips (6 procs), fit 8–14 s |

## Which sounds more human? (honest assessment)

**I could not listen to either file** (no audio device on the box), so "sounds more human" is an inference from measurements; the spec's
blind listening check settles it.

* **Intelligibility: Path A, slightly.** On fresh text A recognises 67 % of words vs 56 % for B; on held-out LJ sentences it flips
  (50 % vs 45 %). Both are far from real speech (92 %). A's strength is explicit, accurate formant structure and clean consonant cues
  that my calibration tuned for ASR; B inherits the same formants but re-renders them through an LPC vocoder, which adds smearing and
  buzz, and its LJ-like voice (f0 185, formants ×1.15) is a worse operating point for a rule-based synth than A's default (0.57 vs 0.33 WER).
* **Closeness to real recordings: Path B.** Its level/tilt/timbre statistics are measurably nearer (14.4 vs 17.6 dB DTW-aligned LSD),
  its overall speaking rate matches the speaker (length error 4.9 % vs 19.9 %), and its excitation mixes pulses with noise according
  to the fitted voicing. A has a "robotic" signature: perfectly steady vowel targets, rule-regular pulses, synthetic bursts.
* **Expectation, not measurement:** B probably sounds a little less robotic in rhythm and timbre but more "vocoded"; A sounds cleaner
  but more robotic. Neither will pass as human; the shape-only distance to real speech (≈ 9 dB) is identical, i.e. the real gap is
  the *formant dynamics and prosody*, which neither path learns well.
* **What limits B:** it can only correct what its prior parametrises. Frame-level corrections averaged per phone-state fix level and tilt
  but cannot add the missing detail, and the fully corrected spectrum (lowest LSD) blurred formants and hurt ASR, so the default keeps
  the prior's fine structure. DTW alignment is biased toward the prior's durations; f0 is nearly unpredictable from text.
* **Next steps with the best expected gain:** a real aligner (needs a toolchain), per-phone formant *trajectory* targets fitted from
  aligned LPC formants (so B corrects F1–F3 rather than the envelope), voicing/aperiodicity bands, stochastic f0/duration sampling.

## Reproduce

```
python tools/fetch_ljspeech_subset.py          # ~1 min, 347 MB
python tools/build_speech_frames.py 700 100    # alignment + frame cache (~2 min)
python tools/fit_speech.py                      # writes ljspeech_fit.npz + docs/speech_fit_report.json
python demos/render_speech.py                   # both demo WAVs
python tools/bench_speech.py                    # docs/speech_benchmark.json (ASR parts need faster-whisper / vosk)
pytest -q                                       # suite incl. tests/speech (dataset/ASR tests skip when absent)
```
