"""Guard the shipped calibration file.

    cd backend && python3 -m scripts.check_calibration app/authn/calibration.json

Failure modes are split (see docs/DECISIONS.md — Phase 4 deliberate fail ACCEPTED, narrow):

- **Advisory / known-fail:** frozen-hash mismatch (Phase 4 deliberate fail ACCEPTED).
  Printed as KNOWN-FAIL (advisory); does **not** set a non-zero exit by itself.
- **Hard fail (never waived by that accept):** any profile with
  ``clone_resistance_validated`` not false; malformed thresholds; status
  ``validated`` without provenance.security_bar.satisfied; and (defense in depth)
  enabling likely-authentic without a satisfied bar on a matching frozen policy.

Exit 1 if and only if there is at least one hard error.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.authn.calibration import Calibration  # noqa: E402
from app.authn.freeze import policy_hash  # noqa: E402


def main(path: str) -> int:
    cal = Calibration.load(path)
    hard: list[str] = []
    advisory: list[str] = []

    # Leakage guard: a frozen final evaluation is only valid for the policy it was run against.
    # Phase 4 deliberate mismatch is ACCEPTED as known-fail / advisory only (not a waive of hard gates).
    if cal.frozen:
        current = policy_hash(Path(path))
        if cal.frozen.get("policy_sha256") != current:
            advisory.append(
                "policy files or calibration changed since the frozen final evaluation "
                f"({cal.frozen.get('policy_commit', '?')[:10]}); that evaluation is now development data. "
                "KNOWN-FAIL (advisory, Phase 4 deliberate fail ACCEPTED). "
                "Remove the 'frozen' block and re-run --final on a fresh final set, or revert the change."
            )

    for name, p in cal.profiles.items():
        if not (0 < p.speaker_reject <= p.speaker_accept <= 1):
            hard.append(f"{name}: speaker thresholds out of order")
        for det, t in p.spoof.items():
            if not (0 < t.clear <= t.flag <= 1):
                hard.append(f"{name}/{det}: spoof thresholds out of order")

        # Forever hard gate: both profiles must keep clone_resistance_validated false.
        # Never waived by the Phase 4 frozen-hash accept. Revisit only after a new final
        # evaluation meets the security bar (docs/DECISIONS.md).
        if p.clone_resistance_validated:
            hard.append(
                f"{name}: clone_resistance_validated must be false on every profile until the "
                "security bar is met (forever hard fail; never waived by Phase 4 frozen-hash accept)"
            )
            bar = cal.provenance.get("security_bar", {})
            if not (
                bar.get("satisfied") is True
                and bar.get("final_eval_set")
                and bar.get("frozen_policy_commit")
                and cal.frozen
                and cal.frozen.get("policy_sha256") == policy_hash(Path(path))
            ):
                hard.append(
                    f"{name}: clone_resistance_validated is true but provenance.security_bar does not "
                    "record a satisfied bar on a frozen final evaluation set (see docs/SECURITY_BAR.md)"
                )

    if cal.status == "validated" and not cal.provenance.get("security_bar", {}).get("satisfied"):
        hard.append("status is 'validated' without provenance.security_bar.satisfied")

    for a in advisory:
        print("KNOWN-FAIL (advisory):", a)
    for e in hard:
        print("ERROR:", e)

    if not hard:
        crv = [n for n, p in cal.profiles.items() if p.clone_resistance_validated]
        note = f"{', frozen' if cal.frozen else ''}"
        if advisory:
            note += f", {len(advisory)} advisory known-fail(s)"
        print(
            f"calibration {cal.version} ({cal.status}{note}): "
            f"{'HARD OK' if not hard else 'HARD FAIL'}, likely-authentic enabled on: {crv or 'none'}"
        )
    return 1 if hard else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "app/authn/calibration.json"))
