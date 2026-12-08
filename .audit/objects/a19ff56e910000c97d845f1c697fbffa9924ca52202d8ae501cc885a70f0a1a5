#!/usr/bin/env python3
"""Stream numberbatch-en-19.08.txt.gz (~325 MB) and keep only a small vocabulary.
The full file is never written to disk. Output: continuum/data/numberbatch_mini.txt
(values rounded to 4 decimals). Numberbatch is CC BY-SA 4.0 (ConceptNet / Luminoso)."""
import gzip
import sys
import urllib.request
from pathlib import Path

URL = "https://conceptnet.s3.amazonaws.com/downloads/2019/numberbatch/numberbatch-en-19.08.txt.gz"
OUT = Path(__file__).resolve().parent.parent / "continuum" / "data" / "numberbatch_mini.txt"
VOCAB = """time sound music letter letters word words light river is a of and the are particle particles
synth loop clock phase wave signal language atom atoms energy rhythm melody tone voice song beat
pulse frequency noise silence space matter mind memory dream glass fire water earth air sun moon star
night day love body breath heart brain machine computer number circle line point field wind sea
mountain tree bird fish dog cat human child mother father friend world life death past future present
hello speak listen hear see think know learn teach play make build break grow change move run walk
dance sing write read red blue green black white dark bright loud quiet fast slow high low big small
old new hot cold good bad beautiful strange free true false one two three many all nothing everything""".split()


def main(max_bytes: int = 1 << 30):
    want = set(VOCAB)
    rows, dim = {}, 300
    req = urllib.request.urlopen(URL)
    size = int(req.headers.get("Content-Length", 0))
    if size > max_bytes:
        sys.exit(f"refusing: {size} bytes > {max_bytes}")
    with gzip.open(req, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            parts = line.split()
            if i == 0:
                dim = int(parts[1]); continue
            if parts[0] in want:
                rows[parts[0]] = " ".join(f"{float(x):.4f}" for x in parts[1:])
                if len(rows) == len(want):
                    break
    with open(OUT, "w", encoding="utf-8") as o:
        o.write(f"{len(rows)} {dim}\n")
        for w in sorted(rows):
            o.write(f"{w} {rows[w]}\n")
    print(f"wrote {len(rows)}/{len(want)} words -> {OUT}")


if __name__ == "__main__":
    main()
