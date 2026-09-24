"""Guard the shipped calibration file.

    python -m scripts.check_calibration app/authn/calibration.json

Fails if the file is malformed, or if any profile enables "likely authentic"
(clone_resistance_validated) without the provenance recording that the
requirements in docs/SECURITY_BAR.md were met on a frozen final evaluation set.
This is what stops a metric improvement from quietly flipping the policy.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.authn.calibration import Calibration  # noqa: E402


def main(path: str) -> int:
    cal = Calibration.load(path)
    errors = []
    for name, p in cal.profiles.items():
        if not (0 < p.speaker_reject <= p.speaker_accept <= 1):
            errors.append(f"{name}: speaker thresholds out of order")
        if not (0 < p.spoof_clear <= p.spoof_flag <= 1):
            errors.append(f"{name}: spoof thresholds out of order")
        if p.clone_resistance_validated:
            bar = cal.provenance.get("security_bar", {})
            if not (bar.get("satisfied") is True and bar.get("final_eval_set") and bar.get("frozen_policy_commit")):
                errors.append(
                    f"{name}: clone_resistance_validated is true but provenance.security_bar does not record a "
                    "satisfied bar on a frozen final evaluation set (see docs/SECURITY_BAR.md)"
                )
    if cal.status == "validated" and not cal.provenance.get("security_bar", {}).get("satisfied"):
        errors.append("status is 'validated' without provenance.security_bar.satisfied")
    for e in errors:
        print("ERROR:", e)
    if not errors:
        print(f"calibration {cal.version} ({cal.status}): OK, likely-authentic enabled on: "
              f"{[n for n, p in cal.profiles.items() if p.clone_resistance_validated] or 'none'}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "app/authn/calibration.json"))
