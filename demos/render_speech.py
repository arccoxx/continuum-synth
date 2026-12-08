#!/usr/bin/env python3
"""Render the speech demos (Path A formant, Path B fitted) -> demo-output/*.wav"""
import json, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from continuum.speech import from_text
from continuum.speech.fitted import FittedModel, synthesize_fitted
from continuum.speech.formant import synthesize
from continuum.synth import write_wav

SENTENCE = "time is a river of sound and letters are particles of light"


def main():
    out = ROOT / "demo-output"; out.mkdir(exist_ok=True)
    t = time.perf_counter(); a = synthesize(from_text(SENTENCE)); ta = time.perf_counter() - t
    write_wav(str(out / "speech_path_a_formant.wav"), a.audio, a.sample_rate)
    m = FittedModel.load()
    t = time.perf_counter(); b = synthesize_fitted(SENTENCE, m); tb = time.perf_counter() - t
    write_wav(str(out / "speech_path_b_fitted.wav"), b.audio, b.sample_rate)
    print(json.dumps({"A": {"seconds": a.duration_s, "render_s": ta, "rtf": ta / a.duration_s},
                      "B": {"seconds": b.duration_s, "render_s": tb, "rtf": tb / b.duration_s}}))


if __name__ == "__main__":
    main()
