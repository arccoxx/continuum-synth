import json
import shutil
from pathlib import Path

from continuum import audit

ROOT = Path(__file__).resolve().parent.parent


def test_repository_audit_chain_valid():
    probs = audit.verify(ROOT, check_files=True)
    assert probs == [], probs
    entries = audit.read_log(ROOT)
    assert entries and entries[0]["prev_hash"] == audit.GENESIS
    assert all("-05:00" in e["ts"] or "-04:00" in e["ts"] for e in entries)   # America/New_York


def test_record_tamper_and_restore(tmp_path):
    (tmp_path / "a.txt").write_text("one")
    audit.record(tmp_path, ["a.txt"], "create")
    (tmp_path / "a.txt").write_text("two")
    new = audit.record(tmp_path, ["a.txt"], "edit")
    assert new[0]["sha256_before"] != new[0]["sha256_after"]
    assert audit.record(tmp_path, ["a.txt"], "noop") == []
    assert audit.verify(tmp_path) == []
    first = audit.read_log(tmp_path)[0]["sha256_after"]
    audit.restore(tmp_path, first, tmp_path / "old.txt")
    assert (tmp_path / "old.txt").read_text() == "one"            # lossless history
    (tmp_path / "old.txt").unlink()
    # unrecorded change detected
    (tmp_path / "a.txt").write_text("three")
    assert any("unrecorded" in p for p in audit.verify(tmp_path))
    (tmp_path / "a.txt").write_text("two")
    # tampering detected
    log = tmp_path / audit.LOG_NAME
    lines = log.read_text().splitlines()
    e = json.loads(lines[0]); e["reason"] = "forged"
    log.write_text("\n".join([json.dumps(e)] + lines[1:]) + "\n")
    assert any("tampered" in p for p in audit.verify(tmp_path))
    # deletion of an entry breaks the chain
    log.write_text(lines[1] + "\n")
    assert any("chain" in p or "seq" in p for p in audit.verify(tmp_path))
