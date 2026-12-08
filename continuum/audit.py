"""Append-only, hash-chained audit log (JSONL) with a content-addressed object store.

Each entry: seq, ts (America/New_York, ISO-8601), path, sha256_before,
sha256_after, reason, prev_hash, entry_hash where
entry_hash = sha256(canonical JSON of all other fields). The genesis prev_hash is
64 zeros. Every recorded version's bytes are copied to .audit/objects/<sha256>,
so no edit is ever lossy: any prior version can be restored from its hash.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import List, Optional

try:
    from zoneinfo import ZoneInfo
    TZ = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    TZ = None

GENESIS = "0" * 64
LOG_NAME = "AUDIT.log"
OBJ_DIR = Path(".audit") / "objects"
EXCLUDE_DIRS = {".git", ".audit", "__pycache__", ".pytest_cache", ".venv", "build", "dist"}
EXCLUDE_FILES = {LOG_NAME}


def sha256_file(path: Path) -> Optional[str]:
    path = Path(path)
    if not path.exists():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def entry_hash(entry: dict) -> str:
    body = {k: v for k, v in entry.items() if k != "entry_hash"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def read_log(root: Path) -> List[dict]:
    p = Path(root) / LOG_NAME
    if not p.exists():
        return []
    with open(p, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def latest_by_path(entries: List[dict]) -> dict:
    out = {}
    for e in entries:
        out[e["path"]] = e["sha256_after"]
    return out


def now_ts() -> str:
    return datetime.now(TZ).isoformat(timespec="seconds")


def record(root, paths, reason: str, force: bool = False) -> List[dict]:
    """Append one entry per changed path. Returns the new entries."""
    root = Path(root).resolve()
    entries = read_log(root)
    last = latest_by_path(entries)
    prev = entries[-1]["entry_hash"] if entries else GENESIS
    seq = len(entries)
    new = []
    lines = []
    for p in paths:
        ap = (root / p).resolve() if not Path(p).is_absolute() else Path(p).resolve()
        rel = ap.relative_to(root).as_posix()
        after = sha256_file(ap)
        before = last.get(rel)
        if before == after and not force:
            continue
        if after is not None:
            obj = root / OBJ_DIR / after
            if not obj.exists():
                obj.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ap, obj)
        e = {"seq": seq, "ts": now_ts(), "path": rel, "sha256_before": before,
             "sha256_after": after, "reason": reason, "prev_hash": prev}
        e["entry_hash"] = entry_hash(e)
        prev = e["entry_hash"]
        last[rel] = after
        seq += 1
        new.append(e)
        lines.append(json.dumps(e, ensure_ascii=False, sort_keys=True))
    if lines:
        with open(root / LOG_NAME, "a", encoding="utf-8") as f:  # append-only
            f.write("\n".join(lines) + "\n")
    return new


def tracked_files(root) -> List[str]:
    root = Path(root).resolve()
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if d not in EXCLUDE_DIRS and not d.endswith(".egg-info"))
        for fn in sorted(fns):
            rel = (Path(dp) / fn).relative_to(root).as_posix()
            if rel in EXCLUDE_FILES or fn.endswith(".pyc"):
                continue
            out.append(rel)
    return out


def verify(root, check_files: bool = True, check_objects: bool = True) -> List[str]:
    """Return a list of problems (empty == valid)."""
    root = Path(root).resolve()
    problems = []
    try:
        entries = read_log(root)
    except json.JSONDecodeError as ex:
        return [f"malformed JSONL: {ex}"]
    prev = GENESIS
    last: dict = {}
    for i, e in enumerate(entries):
        if e.get("seq") != i:
            problems.append(f"entry {i}: seq {e.get('seq')} != {i}")
        if e.get("prev_hash") != prev:
            problems.append(f"entry {i}: broken chain (prev_hash mismatch)")
        if entry_hash(e) != e.get("entry_hash"):
            problems.append(f"entry {i}: entry_hash mismatch (tampered)")
        if e.get("sha256_before") != last.get(e.get("path")):
            problems.append(f"entry {i}: sha256_before does not match previous version of {e.get('path')}")
        last[e.get("path")] = e.get("sha256_after")
        prev = e.get("entry_hash")
        if check_objects and e.get("sha256_after"):
            obj = root / OBJ_DIR / e["sha256_after"]
            if not obj.exists():
                problems.append(f"entry {i}: missing object {e['sha256_after'][:12]}")
            elif sha256_file(obj) != e["sha256_after"]:
                problems.append(f"entry {i}: corrupt object {e['sha256_after'][:12]}")
    if check_files:
        for rel in tracked_files(root):
            cur = sha256_file(root / rel)
            if last.get(rel) != cur:
                problems.append(f"unrecorded change: {rel}")
        for rel, sha in last.items():
            if sha is not None and not (root / rel).exists():
                problems.append(f"file missing but log says present: {rel}")
    return problems


def restore(root, sha: str, dest) -> Path:
    """Restore any recorded version by hash (lossless recovery)."""
    src = Path(root) / OBJ_DIR / sha
    shutil.copyfile(src, dest)
    return Path(dest)
