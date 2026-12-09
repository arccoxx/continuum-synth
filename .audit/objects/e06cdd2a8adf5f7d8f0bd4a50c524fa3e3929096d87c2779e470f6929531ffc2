# continuum-synth

GPU-ready **time-synthesis music software** and a **symbolic language system**
(letters as subatomic particles, words as atoms, phonemes, ConceptNet embeddings,
phonetic spellings) built on **one shared discrete-continual logical interface**,
with clock/time-generator primitives and a closure-loop proof of concept.

By Aidan Collins ([@arccoxx](https://github.com/arccoxx)). Status: foundation (v0.1.0).

```
            text ──► letters (particles) ──► words (atoms)
              │                                   │
              ▼                                   ▼
        phonemes (CMUdict, stress) ◄── Numberbatch embeddings (pitch)
              │
              ▼
   ┌───────────────────────────────────────────────┐
   │  core: DualObject = symbols ⇄ time-signal      │  discretize ∘ continualize = id
   └───────────────────────────────────────────────┘
              ▲                 │
   closure loop (feedback)      ▼
              │        clock: master clock, phase accumulators,
              │        dividers/multipliers, sample-accurate scheduler
              │                 │
              └──── synth: oscillators, ADSR, additive bank (CUDA kernel / numpy)
                                │
                                ▼
                               WAV
```

## Modules

| module | what it does |
|---|---|
| `continuum.core` | `Codec` + `DualObject`: every object is both a symbol sequence (source of truth) and a continuous signal; `continualize`/`discretize` are exact inverses on canonical signals, projection is idempotent, and decoding tolerates noise < 1/K at segment centres. |
| `continuum.clock` | 32-bit fixed-point `PhaseAccumulator`; `TimeGenerator`/`MasterClock` with exact rational tick positions (no drift, block-size invariant) emitting discrete ticks *and* continuous phase; divide/multiply; streaming `ClockDivider`; sample-accurate `EventScheduler`. |
| `continuum.loop` | `ClosureLoop` feeds output back through the interface (`s ← D(f(C(s)))`), detects fixed points/cycles (always closes: finite state), and proves contraction closure. |
| `continuum.synth` | Backend abstraction (CuPy → torch CUDA → numpy), a real CUDA additive-bank kernel, band-limited oscillators, sample-accurate ADSR, clock-driven `render_events`, `time_synthesis_demo`, WAV I/O. |
| `continuum.language` | Letter particles (16-d feature vectors with exact 8-bit code), word atoms (nucleus, mass, charge, spin, order-aware vector), CMUdict phonemes with bundled/rule fallbacks, phonetic respelling + IPA, Numberbatch loader, and `sonify_text`. |
| `continuum.audit` / `tools/audit.py` | Append-only hash-chained `AUDIT.log` + content-addressed store of every file version. |

### Interface invariants (tested)
1. `discretize(continualize(s)) == s` exactly, for any alphabet size K, samples/symbol S and smoothing.
2. `continualize(discretize(x)) == x` for canonical `x`, and `project` is idempotent.
3. Text in **letters mode** (K=256) round-trips byte-exactly; **phoneme mode** round-trips the exact ARPAbet+stress token list (text→phonemes is many-to-one, so exact text lives in letters mode).

### Closure-loop results (tested)
* `f = id`: the loop is closed after 0 steps (round-trip identity).
* Any deterministic `f`: closes to a fixed point or a cycle within K^n steps; `run()` reports which.
* `f(x) = a·x + (1−a)·c`, `c` canonical, `0 ≤ a < ½`: each symbol moves ≥ 1 level toward the target and never overshoots, so the loop reaches the target within K−1 steps with monotonically decreasing distance. The continuous loop converges geometrically with ratio `a` (Banach).
* `a ≥ ½`: quantisation can trap the discrete loop before the target (extra fixed points), a known, tested property.

## Run

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[test]"
pytest -q                                         # 38 tests
python tools/audit.py verify                      # audit chain + files + objects
python demos/render_demos.py                      # -> demo-output/*.wav
```

Demos (`demo-output/`):
* `time_synthesis_demo.wav`: a pentatonic pattern stored as a DualObject, read back through the interface, clocked by a 16th-note generator from the master clock; a ÷4 divider drives a saw bass; the continuous bar phase modulates brightness.
* `sonify_sentence.wav`: "time is a river of sound and letters are particles of light". Phonemes are read back from the continuous signal; vowels are source-filter additive voices (harmonics weighted by F1/F2 formants), fricatives are noise, stops are bursts, nasals/liquids/glides are low-formant voices; each word's pitch comes from its Numberbatch vector.

## CUDA path (RTX 5080 / Windows)

`get_backend("auto")` picks CuPy, then torch CUDA, then numpy (or set `CONTINUUM_BACKEND`).
The CuPy backend compiles `CUDA_ADDITIVE_KERNEL` (one thread per output sample summing
the oscillator bank) with `cupy.RawKernel`. The RTX 5080 is Blackwell (sm_120), so it needs CUDA 12.8+:

```powershell
pip install "cupy-cuda12x>=13.4"          # needs CUDA 12.8+ toolkit/NVRTC on PATH
# or
pip install torch --index-url https://download.pytorch.org/whl/cu128
python -c "from continuum.synth import available_backends; print(available_backends())"
pytest -q   # test_additive_bank_matches_reference runs for every available backend
```

The build machine has no GPU, so CI tests the numpy path and checks that GPU requests
fall back cleanly. Every backend is validated against the same plain-loop reference.
Known next step: the kernel uses FP64 phase and accumulation for exactness, but consumer
GeForce cards run FP64 far slower than FP32, so a float32 kernel with integer phase
(using the same 32-bit accumulator as `PhaseAccumulator`) is the planned fast path.

## Embeddings

`load_numberbatch()` resolves: explicit path → `$CONTINUUM_NUMBERBATCH` → bundled 138-word
excerpt of Numberbatch 19.08 English (`continuum/data/numberbatch_mini.txt`, CC BY-SA 4.0) →
deterministic hashed vectors. Point it at the full `numberbatch-en-19.08.txt.gz` (~325 MB)
to use the full vocabulary; `vocab=`/`limit=` stream it without loading everything.
`tools/make_numberbatch_mini.py` regenerates the excerpt by streaming, never saving the full file.

## Append-only, lossless edits

Every file creation or change is recorded in `AUDIT.log` (JSONL): `seq`, `ts`
(America/New_York), `path`, `sha256_before`, `sha256_after`, `reason`, `prev_hash`,
`entry_hash` (sha256 of the canonical entry). Each version's bytes are kept in
`.audit/objects/<sha256>`, so any earlier version can be restored:

```bash
python tools/audit.py record path/to/file --reason "why"
python tools/audit.py record-all --reason "why"
python tools/audit.py verify
python tools/audit.py restore <sha256> restored.txt
```

`tests/test_audit.py` checks the repository chain and confirms that tampering, deleted
entries and unrecorded edits are detected. `.gitattributes` disables line-ending
conversion so hashes match on every OS.

## License

Code: MIT. `continuum/data/numberbatch_mini.txt`: CC BY-SA 4.0 (ConceptNet Numberbatch).


## Speech rendering (intelligible speech from the symbolic stream)

`continuum.speech` converts phoneme + timing output into spoken audio (distinct from `sonify_text`, which is structural sonification):
**Path A** `continuum.speech.formant`: deterministic Klatt cascade/parallel formant synthesizer;
**Path B** `continuum.speech.fitted`: Path A prior + corrections fitted to a public-domain LJSpeech subset by residual error inversion,
rendered with an LPC-cepstral vocoder. Spec: `docs/specs/speech-rendering-layer.md`; measurements and an honest comparison:
`docs/speech-rendering-comparison.md`; data/licences: `docs/DATASETS.md`.

```bash
python demos/render_speech.py        # demo-output/speech_path_a_formant.wav, speech_path_b_fitted.wav
pytest -q tests/speech               # optional ASR tests need faster-whisper; dataset tests need LJSPEECH_DIR
```


## Reservoir link to pure-symbolic-lm (added 2026-12-09)

`continuum.reservoir` imports the integer reservoir from
[`arccoxx/pure-symbolic-lm`](https://github.com/arccoxx/pure-symbolic-lm) (pinned to one commit in
`pyproject.toml`) and drives it with a signal read through `Codec.discretize`. This is the first
code-level connection between the two repositories; earlier mentions were comments and documents.

On per-sample waveform classification (sine, saw, square, triangle; chance 0.250; five seeds):

| method | mean accuracy |
|---|---:|
| pslm integer reservoir (imported) | 0.250 |
| textbook echo-state network, same size | 0.801 |
| delay line plus squares, no reservoir | 0.499 |

The link runs, and it shows that the pslm reservoir does not yet work as a reservoir: it never
forgets its starting state. The measurement, the cause, and the two changes that would fix it are in
[docs/RESERVOIR_LINK.md](docs/RESERVOIR_LINK.md).

```bash
pip install -e ".[test]"                  # installs the pinned pslm on Python >= 3.11
python tools/bench_reservoir.py           # prints the table above
```


### Update, 2026-12-09: reservoir version 2

Both faults were fixed in `pure-symbolic-lm` as a second substrate (`pslm/reservoir/substrate_v2.py`),
and this repository is repinned to it. Same test, same five seeds:

| method | mean accuracy |
|---|---:|
| pslm reservoir, version 1 | 0.250 |
| pslm reservoir, version 2 | 0.912 |
| textbook echo-state network, same size, untuned | 0.801 |

Version 2 forgets its start within 100 steps. Its settings were chosen on separate development seeds;
the textbook network was not tuned, so the comparison shows that version 2 works, not that it is better.
Details and the limits are at the end of [docs/RESERVOIR_LINK.md](docs/RESERVOIR_LINK.md).
