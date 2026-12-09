# Reservoir link

This is the first code-level connection between `continuum-synth` and another repository. Before 2026-12-09 the two repositories only mentioned each other in comments and documents.

## What is connected

`continuum/reservoir/` imports the integer reservoir from `arccoxx/pure-symbolic-lm` (`pslm.reservoir.substrate.Reservoir`). It is not copied. `pyproject.toml` pins it to commit `c32e1d52786453ab37ce307bbbbe1b22a910708e`, and `pip install -e ".[test]"` installs it, so CI runs it.

The path a signal takes:

1. `continuum.synth` oscillators make an audio signal.
2. `continuum.core.Codec.discretize` reads it as 16-level symbols. This is the shared interface.
3. Each symbol is fed to the pslm reservoir, one step per sample.
4. A linear ridge readout is fit on the reservoir states.

`pslm` needs Python 3.11 or newer. On 3.10 the link is not installed and the pslm tests skip.

## The test

Name the waveform that is playing, sample by sample. A stream is 60 segments of 400 samples at 8 kHz. Each segment is a sine, saw, square, or triangle at a random pitch between 100 and 800 Hz, with a random phase and a little noise. The four classes are balanced, so chance is 0.250. The readout is fit on one stream and scored on a second stream with different pitches. Five seeds.

Every method gets the same quantised signal and the same readout.

| method | features | mean | min | max |
| --- | ---: | ---: | ---: | ---: |
| pslm integer reservoir (imported) | 48 | 0.250 | 0.248 | 0.253 |
| textbook echo-state network (tanh, numpy) | 48 | 0.801 | 0.715 | 0.894 |
| delay line, no reservoir | 48 | 0.258 | 0.225 | 0.280 |
| delay line plus squares | 96 | 0.499 | 0.491 | 0.507 |

The numbers are in `docs/reservoir_benchmark.json`. `python tools/bench_reservoir.py --write` rebuilds it.

## What it shows

The connection works: the reservoir is imported, driven by a continuum signal, and scored. The result is that the pslm reservoir scores exactly chance on this task. A standard reservoir of the same size scores 0.801.

The reason is measurable. A reservoir has to forget where it started. That is the echo-state property: start it from two different states, feed both the same input, and the two states must come together. Otherwise the state depends on the whole history and a readout cannot generalise.

| steps of shared input | pslm reservoir: units still different (of 48) | textbook network: largest state difference |
| ---: | ---: | ---: |
| 1 | 48 | 0.84 |
| 10 | 48 | 0.33 |
| 100 | 48 | 0.00003 |
| 1000 | 47 | 0 |

The pslm reservoir never forgets. A change of 1 in a single unit spreads to all 48 units within 10 steps and stays. Two things in `pslm/reservoir/substrate.py` cause this:

- The state is kept in range by wrapping (modulo 255), not by saturating. Wrapping does not shrink differences. That module's own docstring records that dividing by the gain unit made every trajectory collapse to 0, and that the division was removed. Without it the update is not a contraction, although the spec check still calls it one.
- Each input symbol is turned into input weights by a hash of its name. Level 7 and level 8 of a signal get unrelated weights, so the reservoir cannot use the fact that they are close.

So the pslm reservoir behaves like a hash of the input history. This is consistent with its 0.049 on the 5,000-word spelling test in that repository.

## What to change next

These are in `pure-symbolic-lm`, not here. After either change, repin the commit in `pyproject.toml` and rerun the benchmark.

1. Saturate, do not wrap, and restore a contraction so two starts converge. `test_pinned_pslm_reservoir_never_forgets_its_start` will then fail, which is the signal to rewrite this page.
2. Give the reservoir a numeric input path, so a signal level drives the units in proportion.

## Limits of this test

- One task, synthetic signals, one readout. It is a first measurement, not a survey.
- The textbook network uses one untuned setting (spectral radius 0.9, leak 0.3). It is a reference, not a tuned competitor.
- A plain delay line scores chance because a linear readout cannot tell these waveforms apart from raw samples. That is why the squared version is listed.
