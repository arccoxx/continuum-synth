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
