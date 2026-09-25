"""Kinvox-CM policy fingerprint and freeze record.

The fingerprint covers everything that decides an outcome on the final set: the decision rule
and fusion code, the promoted models (by checkpoint hash), the fusion parameters, the thresholds,
the speaker model choice, the generator registry, the speaker partition and the evaluation
conditions. Changing any of them after the final set was scored makes that set development data.

    python -m kinvox_ml.freeze write   # after committing the champion bundle -> FROZEN.json
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

PKG = Path(__file__).resolve().parent
POLICY_FILES = ["policy.py", "fusion/fuse.py", "registry.py", "partition.py", "augment.py", "artifacts.json",
                "partitions/speakers_v1.json", "champion/bundle.json"]


def policy_hash() -> str:
    h = hashlib.sha256()
    for rel in POLICY_FILES:
        p = PKG / rel
        h.update(rel.encode() + b"\0" + (p.read_bytes() if p.exists() else b"<missing>") + b"\0")
    bundle = PKG / "champion" / "bundle.json"
    if bundle.exists():  # the checkpoints the bundle names, by content
        for m in json.loads(bundle.read_text()).get("detectors", {}).values():
            h.update(m["checkpoint_hash"].encode())
    return h.hexdigest()


def write() -> Path:
    root = PKG.parent
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "kinvox_ml"], cwd=root, capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit(f"commit kinvox_ml first:\n{dirty}")
    rec = {"policy_sha256": policy_hash(), "policy_commit": subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip(),
           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "files": POLICY_FILES,
           "note": "FINAL generators (zipvoice, pocket, matcha, supertonic) had not been run before this record was written"}
    out = PKG / "FROZEN.json"
    out.write_text(json.dumps(rec, indent=1))
    return out


if __name__ == "__main__":
    if sys.argv[1:] == ["write"]:
        print(write())
    else:
        print(policy_hash())
