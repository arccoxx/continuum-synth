# History notes

Append-only corrections to the project record.

## 2026-12-08: PR #1 description correction

PR #1 ("Speech rendering layer: Path A Klatt formant synth + Path B LJSpeech-fitted vocoder",
merge commit `2c97991ceb38ba43980683a061de1e9ff36ea1ec`) said "CI workflow included". That was inaccurate.
The GitHub Actions workflow `.github/workflows/ci.yml` was added to main earlier, in commit
`2c667f5` (2026-12-08 13:07 -0500), before PR #1 existed. PR #1 did not add or change any
`.github` file. It added 81 files and changed 3: `AUDIT.log` and `README.md` (append-only),
and `pyproject.toml`, where the `test` dependency line gained `scipy>=1.9`. The previous
`pyproject.toml` is preserved in `.audit/objects/`.

## 2026-12-08: scipy in the test dependencies

After checking, `scipy` stays in the `test` dependencies because the speech code and tests import it
(`scipy.signal.lfilter`, `scipy.linalg.solve_toeplitz`, `scipy.sparse`, `scipy.io.wavfile`), and
`tests/speech/conftest.py` skips the whole speech suite when it is missing. The reason is documented in a
comment in `pyproject.toml`.

## 2026-12-09: first code-level link to pure-symbolic-lm

Until this date `continuum-synth` and `pure-symbolic-lm` did not use each other's code. This repository
mentioned `pure-symbolic-lm` in `continuum/speech/fitted/fit.py` and `docs/speech-rendering-comparison.md`
("mirrors the loop"), and `pure-symbolic-lm` did not mention this repository at all. `continuum/reservoir/`
now imports `pslm.reservoir.substrate` from a pinned commit. The first measurement and what it showed are
in `docs/RESERVOIR_LINK.md`. Committed directly on `main`, with no branch and no pull request.

## 2026-12-09: repinned to pure-symbolic-lm 67527e7 (reservoir version 2)

`pyproject.toml` now pins `pslm` to `67527e7504663f843344268e2ae211d37c5a81ff`, which adds
`pslm/reservoir/substrate_v2.py`. `continuum/reservoir/` imports both versions. On the waveform task
version 1 scores 0.250 and version 2 scores 0.912 (five seeds, chance 0.250). The first measurement in
`docs/RESERVOIR_LINK.md` is kept as written; the update is appended to it.
