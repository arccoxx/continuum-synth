#!/usr/bin/env python3
"""Audit CLI.
  python tools/audit.py record PATH... --reason "why"   # append entries for changed files
  python tools/audit.py record-all --reason "why"       # every tracked file that changed
  python tools/audit.py verify [--no-files]             # verify hash chain (+ files, objects)
  python tools/audit.py status                          # list unrecorded changes
  python tools/audit.py restore SHA DEST                # recover any recorded version
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from continuum import audit  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("record"); r.add_argument("paths", nargs="+"); r.add_argument("--reason", required=True)
    ra = sub.add_parser("record-all"); ra.add_argument("--reason", required=True)
    v = sub.add_parser("verify"); v.add_argument("--no-files", action="store_true")
    sub.add_parser("status")
    rs = sub.add_parser("restore"); rs.add_argument("sha"); rs.add_argument("dest")
    a = ap.parse_args(argv)
    if a.cmd == "record":
        new = audit.record(ROOT, a.paths, a.reason)
    elif a.cmd == "record-all":
        new = audit.record(ROOT, audit.tracked_files(ROOT), a.reason)
    elif a.cmd == "verify":
        probs = audit.verify(ROOT, check_files=not a.no_files)
        n = len(audit.read_log(ROOT))
        if probs:
            print("\n".join(probs)); print(f"FAIL ({len(probs)} problems, {n} entries)")
            return 1
        print(f"OK: {n} entries, chain intact" + ("" if a.no_files else ", all files match"))
        return 0
    elif a.cmd == "status":
        probs = [p for p in audit.verify(ROOT) if p.startswith(("unrecorded", "file missing"))]
        print("\n".join(probs) or "clean")
        return 0
    elif a.cmd == "restore":
        print(audit.restore(ROOT, a.sha, a.dest)); return 0
    for e in new:
        print(f"{e['seq']:5d} {e['path']}  {str(e['sha256_before'])[:10]} -> {str(e['sha256_after'])[:10]}")
    print(f"{len(new)} entries appended")
    return 0


if __name__ == "__main__":
    sys.exit(main())
