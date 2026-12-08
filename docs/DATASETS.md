# Datasets and third-party models used by the speech layer

| item | use | license / terms | size |
|---|---|---|---|
| **LJ Speech 1.1** (Keith Ito; https://keithito.com/LJ-Speech-Dataset/) | Path B fitting + held-out evaluation | **Public domain** (recordings of public-domain LibriVox books; transcripts from public-domain texts) | full: 13,100 clips / 2.6 GB archive (never stored). Subset used: first 260 MB of the `.tar.bz2` stream → 1,238 clips, 347 MB extracted on the build box; 1,038 clips usable (all words in CMUdict, no digits); **634 fit / 96 held-out clips = 230.6 MB of WAV, 72 min** |
| CMU Pronouncing Dictionary via `pronouncing` | phoneme lookup | BSD-style (CMU) | small |
| ConceptNet Numberbatch excerpt | existing language layer | CC BY-SA 4.0 | 311 KB |
| faster-whisper `tiny.en` (CTranslate2 int8) | optional ASR intelligibility metric only | MIT | 75 MB, not in repo |
| Vosk `vosk-model-small-en-us-0.15` | optional second ASR metric | Apache-2.0 | 68 MB, not in repo |

The raw LJSpeech audio is **not** committed. `docs/speech_fit_train_ids.json` lists the clip ids used for fitting and for held-out
evaluation (split = `sha1(id) % 10 == 0` → held-out). `tools/fetch_ljspeech_subset.py` re-creates the subset (it fetches a different
set of clips only if the upstream archive order changes). The fitted parameters (`continuum/speech/fitted/ljspeech_fit.npz`, 96 KB,
27,842 floats) are derived data, not audio.

No pretrained neural TTS or vocoder is used anywhere. `pyworld` (WORLD) could not be built on the box (no C++ compiler), so Path B
uses its own numpy LPC-cepstral vocoder.
