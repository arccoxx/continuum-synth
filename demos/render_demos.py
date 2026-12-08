#!/usr/bin/env python3
"""Render the demo WAVs into demo-output/."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from continuum.language import sonify_text  # noqa: E402
from continuum.synth import get_backend, time_synthesis_demo, write_wav  # noqa: E402

SENTENCE = "time is a river of sound and letters are particles of light"


def main():
    out = ROOT / "demo-output"
    out.mkdir(exist_ok=True)
    be = get_backend()
    print("backend:", be)
    y, info = time_synthesis_demo(44100, 4.0, 120, backend=be)
    p1 = write_wav(str(out / "time_synthesis_demo.wav"), y, 44100)
    print(p1, json.dumps(info))
    y2, info2 = sonify_text(SENTENCE, 44100, 100, backend=be)
    p2 = write_wav(str(out / "sonify_sentence.wav"), y2, 44100)
    print(p2, json.dumps({k: info2[k] for k in ("roundtrip", "respelling", "events", "seconds", "embedding_sources")}))


if __name__ == "__main__":
    main()
