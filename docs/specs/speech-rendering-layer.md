# Speech-rendering layer (spec + as-built notes)

Status: implemented on branch `feat/speech-rendering-two-paths` (originally scoped as spec-only with xfail tests; the scope was
widened to "build and test both paths", so the tests below are live, not xfail). `main` is untouched.

The layer sits **downstream of the symbolic language model's text output** and turns structured phonemes + timing into
intelligible speech. It is **not** `continuum.language.sonify_text`: that function (unchanged) maps phoneme *structure* to
musical events (structural sonification; Whisper transcribes it at WER > 0.9, see `tests/speech/test_asr.py`). Nothing in
`continuum.core / clock / loop / synth / language / audit` was edited; the new code lives in `continuum/speech/`.

## 1. Pipeline

```
 symbolic core output                 continuum/speech
 ───────────────────                  ────────────────────────────────────────────────────────────────────────────
 text / DualObject  ──intake.py──►  Utterance (schema continuum.speech/1)
 (continuum.language)               words + PhonemeEvent[symbol, stress, word_index, onset?, duration?, f0_hz?]
                                         │  validate (R1–R9)     duration.py: Klatt-style duration rules fill gaps
                                         ▼
                                    timed phoneme stream (integer samples, contiguous or with explicit gaps)
                                         │
              ┌──────────────────────────┴───────────────────────────┐
              ▼ PATH A  formant/ (deterministic)                      ▼ PATH B  fitted/ (data-fitted)
   planner.py: phoneme → targets F1–F3, BW, nasal,        prior = Path A render (LJ-matched voice)
     source sub-intervals (closure/burst/aspiration),     + corrections θ (fit.py, residual error inversion):
     coarticulation blends, per-frame tracks (2.5 ms)       spectral envelope (LPC cepstrum), voicing, f0, duration
   prosody.py: F0 contour (declination, accents, fall)    vocoder.py: min-phase LPC-cepstral source-filter OLA
   klatt.py: glottal source → nasal pole/zero →                         │
     cascade F1..F5  + parallel frication/burst bank                    │
              │                                                          │
              └──────────────► SpeechResult(audio, segments, tracks) ◄───┘
                                         │
                                  continuum.synth.write_wav  → WAV (16-bit PCM)
```

Mermaid version:

```mermaid
flowchart LR
  T[symbolic text / DualObject] --> I[intake: Utterance schema + validation]
  I --> D[duration model + F0 contour]
  D --> A[Path A: Klatt cascade/parallel]
  D --> P[Path A prior render]
  P --> B[Path B: fitted corrections + LPC-cepstral vocoder]
  A --> W[WAV]
  B --> W
```

## 2. Intake: schema `continuum.speech/1`

```json
{
  "schema_version": "continuum.speech/1",
  "sample_rate": 22050,
  "words": ["hello", "world"],
  "events": [
    {"symbol": "SIL", "duration": 1323},
    {"symbol": "HH", "word_index": 0},
    {"symbol": "EH", "stress": 0, "word_index": 0, "duration": 1500, "onset": 1323, "f0_hz": 130.0},
    {"symbol": "L",  "word_index": 0},
    {"symbol": "OW", "stress": 1, "word_index": 0}
  ],
  "meta": {}
}
```

* **symbol**: ARPAbet base symbol (the 39 CMUdict phonemes) or `SIL`. Parsers also accept `"AH0"` (stress folded out) and IPA
  (`"ˈɑ"`, `"ʃ"`, ... via the `PHONEMES` table; `ˈ`/`ˌ` become stress 1/2).
* **stress**: 0/1/2 (vowels only, `null` for consonants and SIL; `null` on a vowel is treated as 0).
* **word_index**: index into `words`; `null` only for `SIL`.
* **onset / duration**: integer samples at `sample_rate`. `Utterance.from_dict(d, time_unit="seconds")` accepts
  `onset_s`/`duration_s` and rounds half-to-even. Both optional: missing durations are predicted; missing onsets are contiguous.
* **f0_hz**: optional pitch anchor at the event centre; the contour is rescaled to pass through anchors.

Validation (`Utterance.problems()` / `.validate()`, all violations reported together as `SchemaError`):

| rule | check |
|---|---|
| R1 | `schema_version == "continuum.speech/1"` |
| R2 | `8000 <= sample_rate <= 48000` (int) |
| R3 | symbol is one of the 39 ARPAbet phonemes or `SIL` |
| R4 | stress ∈ {0,1,2,null}; only vowels carry stress |
| R5 | non-SIL `word_index` ∈ [0, len(words)) and non-decreasing |
| R6 | `duration` int ∈ [1, 3 s]; `onset` int ≥ 0 |
| R7 | `onset` ⇒ `duration`; events non-overlapping and ordered (gaps render as silence) |
| R8 | `f0_hz` ∈ [40, 800] |
| R9 | at least one non-SIL event |

**Mapping from existing outputs** (`continuum/speech/intake.py`, read-only adapters):

* `from_text(text)`: `pronounce()` (CMUdict via `pronouncing`, bundled table, letter-to-sound rules) → events; punctuation → `SIL`
  pauses (, 160 ms; . ! ? 320 ms); lead 60 ms / tail 140 ms silence.
* `from_dual(dual)`: reads a phoneme-mode `DualObject` **through the interface** (`codec.discretize(dual.signal)`), maps tokens
  (`"AH0"`) to events, drops interior `SIL` word separators (recorded as word indices). The dual's structural timing
  (`codec.S` samples/symbol) is ignored unless `use_dual_timing=True`, because it is a sonification clock, not a speech clock.

## 3. Mapping: phonemes → acoustic parameters

### Path A (deterministic, `continuum/speech/formant/`)

* **Targets** (`table.py`): vowels F1–F3 (male adult, Klatt/Peterson–Barney), BW 60/90/150 Hz, F4 3300/F5 3750 fixed (scaled by
  `Voice.formant_scale`); diphthongs have two targets (glide across the vowel); AH0 → schwa; sonorants (L R W Y M N NG) have formant
  targets and `av`; nasals use a nasal pole (270 Hz) / zero (M 1000, N 1700, NG 2300 Hz) pair blended by a coupling track (vowels before
  nasals get 0.35 coupling).
* **Sources** (per 2.5 ms frame): voicing = differentiated Rosenberg-C glottal flow with jitter/shimmer (`AV`); aspiration noise
  through the cascade (`AH`, HH and post-stop VOT, 45 ms before a vowel); frication/burst noise through a 3-resonator parallel
  bandpass bank with per-phoneme `(freq, bw, amp)` (`AF`; S 5.2 kHz, SH 2.7 kHz, F/TH broad, bursts per place); voiced fricatives
  get glottal-cycle amplitude modulation; stops = closure (voice bar if voiced) | burst (8–12 ms) | aspiration; affricates = closure | frication.
* **Coarticulation**: consonants carry *locus* targets `F = locus + c·(vowel − locus)` (c≈0.45–0.7; F1 low for stops), so place cues
  appear as formant transitions. Between units formants/bandwidths/nasal coupling blend linearly over ≤ 50 ms; the window is placed
  *inside* the sonorant when the neighbour is an obstruent/silence (transition is audible in voicing), else centred on the boundary.
  Boundaries stay at the requested sample.
* **Duration model** (`duration.py`): `dur = MIN + (INH−MIN)·PCT/100` (Klatt 1979 table), PCT 100/85/55 for stress 1/2/0, ×1.15 before voiced and
  ×0.9 before voiceless obstruents, ×1.35 phrase-final syllable, `rate` divisor. Explicit durations are never changed.
* **F0 contour** (`prosody.py`): `f0_mean·(1 + d·(0.5 − t/T))` declination (d = 0.25), Gaussian accents on stress-1 (+14 %) and
  stress-2 (+7 %) vowels, −12 % final fall over the last vowel, anchors honoured.
* Output stage: cascade tilt compensation (`y[n] − 0.8·y[n−1]`), −32 dB noise floor (digital silence is unnatural and hurts ASR),
  peak-normalised to 0.9. Calibration note: the fricative/stop/nasal source levels and intrinsic vowel gains were calibrated **once**
  against aligned LJSpeech RMS levels (see comparison doc); the runtime code has no learned weights.

### Path B (data-fitted, `continuum/speech/fitted/`)

* Prior = Path A render with an LJ-matched voice (f0 185 Hz, formant scale 1.15). Frame representation: 32 LPC-cepstral coefficients
  (c0 = log gain) at 5 ms, f0, voicing strength.
* Corrections θ added to the prior: global bias; per-(phone, state) with a 3-state hat basis over the segment; left-context-class and
  right-context-class terms per phone (`fit.py`). Same machinery fits voicing strength; log-duration (per phone, per stress); log-f0
  (bias, utterance slope, accents, final fall, per phone).
* Rendering: min-phase filters from cepstra (homomorphic folding), Hann OLA, unit-power excitation = √v·pulse train + √(1−v)·noise.
  By default only c0–c11 corrections are applied (`n_corr=12`) so the prior's formant detail survives.

## 4. Output: acceptance criteria (all executable)

| criterion | test |
|---|---|
| measured F1/F2/F3 of steady vowels within 10 %/6 %/6 % of targets (LPC tracking of the rendered audio) | `test_formant.py::test_vowel_formant_tracks_within_tolerance` |
| diphthong glide direction; consonant→vowel F2 transition; formant-scale response | `test_diphthong_glides`, `test_coarticulation_transition_into_vowel`, `test_formant_scale_moves_formants` |
| voiced/unvoiced segmentation ≥ 85 % of segment interiors correct (autocorrelation voicing detector on the audio) | `test_voiced_unvoiced_segmentation` |
| durations sample-accurate: `len(audio) == total_samples`, segment table equals input, explicit durations honoured, acoustic onset within 8 ms | `test_durations_sample_accurate`, `test_acoustic_onset_matches_boundary` |
| energy envelope: stressed vowels > weak fricatives > silence; fricative centroids S > SH > F; nasal murmur < 700 Hz; stop release ≫ closure | `test_energy_envelope_and_manner_classes`, `test_fricative_spectra_and_nasal_murmur`, `test_stop_structure_closure_burst_aspiration` |
| no clipping / NaN, peak ≤ 0.95; deterministic; works at 16 kHz; faster than real time | `test_no_clipping_and_finite`, `test_deterministic_and_other_sample_rate`, `test_render_speed_is_faster_than_realtime` |
| fitting loop: residual strictly decreases per sweep, halts at a fixed point, recovers planted parameters, rejects harmful updates | `test_fitted.py::test_inversion_loop_*`, `test_acceptance_rule_*` |
| held-out residual: fitted LSD < 0.75 × prior LSD on never-fitted clips (report) and recomputed from audio (needs LJSpeech) | `test_committed_model_and_report`, `test_heldout_residual_recomputed_from_audio` |
| alignment (DTW) recovers a known warp; real-clip alignment monotone | `test_dtw_recovers_known_time_warp`, `test_alignment_on_real_clips` |
| optional ASR (faster-whisper tiny.en): WER < 0.65 on 6 sentences, both paths; structural sonification WER > 0.9 | `test_asr.py` (skipped when ASR missing) |

**Human listening check** (not automatable; needed before calling either path "natural"): play the two demo WAVs and a 10-sentence
set (5 from `tools/bench_speech.py` FRESH list) blind, in random order, on headphones. For each, note (a) words you could transcribe
without the text, (b) 1–5 naturalness, (c) artefacts (buzz, clicks, mushy consonants). Pass bar for "intelligible": ≥ 80 % of words
transcribed for A and B; "human-like" is *not* claimed by this spec.

## 5. Module layout and constraints

```
continuum/speech/{schema,intake,duration,prosody,analysis,asr}.py
continuum/speech/formant/{table,planner,klatt}.py        # Path A
continuum/speech/fitted/{dataset,align,extract,fit,model,vocoder,synth}.py + ljspeech_fit.npz   # Path B
tests/speech/test_{schema,duration_prosody,formant,fitted,asr}.py
tools/{fetch_ljspeech_subset,build_speech_frames,fit_speech,bench_speech}.py   demos/render_speech.py
```

Existing modules are unmodified (`continuum.language` is only imported). Additive edits to existing files: `pyproject.toml` (extras),
`README.md` (a section). Every change is logged in `AUDIT.log`.
