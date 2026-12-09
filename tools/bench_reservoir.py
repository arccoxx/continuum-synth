#!/usr/bin/env python3
"""Run the waveform task for several seeds and write docs/reservoir_benchmark.json.

    python tools/bench_reservoir.py            # print the table
    python tools/bench_reservoir.py --write    # also write the JSON report
"""
import argparse
import json
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from continuum.reservoir import drive, run_task  # noqa: E402

SEEDS = (0, 1, 2, 3, 4)
METHODS = ("pslm_reservoir", "pslm_reservoir_v2", "textbook_esn", "delay_line", "delay_line_squared")


def pslm_pin() -> str:
    """The commit pslm was installed from, as pip recorded it."""
    try:
        text = metadata.distribution("pslm").read_text("direct_url.json")
        return json.loads(text)["vcs_info"]["commit_id"] if text else "unknown"
    except Exception:
        return "unknown"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    a = ap.parse_args(argv)
    if not drive.PSLM_AVAILABLE:
        print("pslm is not installed; install with: pip install -e '.[link]'")
        return 1
    runs = [run_task(seed) for seed in SEEDS]
    summary = {}
    for m in METHODS:
        vals = [r[m] for r in runs]
        summary[m] = {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}
    report = {
        "task": "per-sample waveform classification (sine, saw, square, triangle), 4 balanced classes",
        "chance": 0.25,
        "pslm_commit": pslm_pin(),
        "pslm_reservoir_sha256": drive.pslm_reservoir(48, 0).sha256(),
        "pslm_reservoir_v2_sha256": drive.pslm_v2_reservoir(48, 0).sha256(),
        "seeds": list(SEEDS),
        "summary": summary,
        "runs": runs,
    }
    print(f"{'method':22s} {'mean':>6s} {'min':>6s} {'max':>6s}   (chance 0.250)")
    for m in METHODS:
        s = summary[m]
        print(f"{m:22s} {s['mean']:6.3f} {s['min']:6.3f} {s['max']:6.3f}")
    print("pslm reservoir, units still differing between two starts:", runs[0]["pslm_forgetting"])
    print("pslm reservoir v2, largest state difference in counts of 4096:", runs[0]["pslm_v2_forgetting"])
    print("textbook ESN, largest state difference between two starts:", runs[0]["esn_forgetting"])
    if a.write:
        out = ROOT / "docs" / "reservoir_benchmark.json"
        out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print("wrote", out.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
