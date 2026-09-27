"""Policy fingerprint used to detect calibration/evaluation leakage.

A final held-out evaluation is only valid for the exact decision policy it was
run against. `policy_hash()` covers every file that can change a decision. The
harness records it when it scores the final fold; check_calibration.py fails
when the recorded hash no longer matches the code.
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
POLICY_FILES = [
    HERE / "engine.py",
    HERE / "quality.py",
    HERE / "calibration.py",
    HERE / "antispoof.py",
    HERE / "challenge.py",
    HERE / "replay.py",
    HERE / "evidence.py",
    HERE / "channel.py",
    HERE.parent / "voice.py",
]


def policy_hash(calibration_path: Path | None = None) -> str:
    h = hashlib.sha256()
    for f in POLICY_FILES:
        h.update(f.name.encode() + b"\0" + f.read_bytes() + b"\0")
    cal = json.loads((calibration_path or HERE / "calibration.json").read_text())
    cal.pop("frozen", None)  # the frozen block is derived from this hash, so it cannot be part of it
    h.update(json.dumps(cal, sort_keys=True).encode())
    return h.hexdigest()
