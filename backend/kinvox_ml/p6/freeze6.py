"""Phase 6 policy fingerprint, freeze record and one-shot final guard.

    python -m kinvox_ml.p6.freeze6 write     # clean tree required -> kinvox_ml/p6/FROZEN6.json
    python -m kinvox_ml.p6.freeze6 check     # prints current hash and whether it matches FROZEN6.json

The fingerprint covers every file that decides a Phase 6 final outcome: the registry and
partitions, provenance rules, channel conditions, streaming model, evidence policy, decision
pipeline, speaker calibration, the security bar, the champion bundle (and the head checkpoint it
names, by content hash) and the enrolment cohort. FROZEN6.json must be written before any FINAL
generator is run: `write` refuses if FINAL generator output already exists.

One-shot: the final evaluation writes FINAL_STARTED.json before scoring; a second start with the
same fingerprint is refused, and a start with a different fingerprint is refused too (the final
set would have become development data).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent            # kinvox_ml/p6
ML = PKG.parent                                   # kinvox_ml
BACKEND = ML.parent
REPO = BACKEND.parent
FROZEN = PKG / "FROZEN6.json"
STARTED = PKG / "FINAL_STARTED.json"
FINAL_GEN = BACKEND / "p6_data" / "final_gen"
POLICY_FILES = ["p6/registry6.py", "p6/provenance.py", "p6/augment6.py", "p6/streaming.py", "p6/evidence_schema.py", "p6/pipeline6.py",
                "p6/speaker6.py", "p6/heads.py", "p6/backbones.py", "p6/bank6.py", "p6/eval_final6.py", "p6/final_set6.py",
                "champion_p6/bundle.json", "champion_p6/deployment/bundle.json"]
DOC_FILES = ["docs/KINVOX_CM_SECURITY_BAR_PHASE6.md"]


def policy_hash() -> str:
    h = hashlib.sha256()
    for rel in POLICY_FILES:
        p = ML / rel
        h.update(rel.encode() + b"\0" + (p.read_bytes() if p.exists() else b"<missing>") + b"\0")
    for rel in DOC_FILES:
        p = REPO / rel
        h.update(rel.encode() + b"\0" + (p.read_bytes() if p.exists() else b"<missing>") + b"\0")
    for rel in ("champion_p6/bundle.json", "champion_p6/deployment/bundle.json"):
        bundle = ML / rel
        if bundle.exists():
            b = json.loads(bundle.read_text())
            h.update(str(b.get("checkpoint_hash")).encode())
            h.update(str(b.get("speaker", {}).get("cohort_sha256")).encode())
    return h.hexdigest()


def final_outputs_exist() -> list[str]:
    return sorted(str(p) for p in FINAL_GEN.rglob("*.wav"))[:5] if FINAL_GEN.exists() else []


def write() -> Path:
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "kinvox_ml", "../docs/KINVOX_CM_SECURITY_BAR_PHASE6.md"], cwd=BACKEND,
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"commit first:\n{dirty}")
    if final_outputs_exist():
        raise SystemExit("FINAL generator output already exists: the freeze must precede final generation")
    if FROZEN.exists():
        raise SystemExit("FROZEN6.json exists: Phase 6 is frozen once")
    rec = {"policy_sha256": policy_hash(), "policy_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=BACKEND, capture_output=True,
                                                                          text=True).stdout.strip(),
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": POLICY_FILES + DOC_FILES,
           "final_generator_outputs_at_freeze": 0}
    FROZEN.write_text(json.dumps(rec, indent=1))
    return FROZEN


def require_frozen() -> dict:
    if not FROZEN.exists():
        raise PermissionError("Phase 6 is not frozen: FINAL generation and evaluation are refused")
    rec = json.loads(FROZEN.read_text())
    if rec["policy_sha256"] != policy_hash():
        raise PermissionError("policy changed after the freeze: the final set would be development data")
    return rec


def start_final() -> dict:
    rec = require_frozen()
    if STARTED.exists():
        raise PermissionError(f"final evaluation already started: {STARTED.read_text()[:200]}")
    s = {"policy_sha256": rec["policy_sha256"], "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    STARTED.write_text(json.dumps(s, indent=1))
    return s


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        print(write())
    else:
        h = policy_hash()
        print(h, "matches FROZEN6.json" if FROZEN.exists() and json.loads(FROZEN.read_text())["policy_sha256"] == h else "(not frozen / differs)")
