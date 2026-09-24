"""The calibration guard refuses unsafe or stale calibration files."""

import json
from pathlib import Path

from app.authn.freeze import policy_hash
from scripts.check_calibration import main as check

SHIPPED = Path("app/authn/calibration.json")


def write(tmp_path, raw):
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(raw))
    return str(p)


def test_shipped_calibration_passes_and_is_conservative(capsys):
    assert check(str(SHIPPED)) == 0
    raw = json.loads(SHIPPED.read_text())
    assert not any(p.get("clone_resistance_validated") for p in raw["profiles"].values())


def test_enabling_likely_authentic_without_bar_provenance_is_refused(tmp_path):
    raw = json.loads(SHIPPED.read_text())
    raw["profiles"]["wideband"]["clone_resistance_validated"] = True
    assert check(write(tmp_path, raw)) == 1


def test_enabling_with_bar_but_stale_freeze_is_refused(tmp_path):
    raw = json.loads(SHIPPED.read_text())
    raw["profiles"]["wideband"]["clone_resistance_validated"] = True
    raw["provenance"]["security_bar"] = {"satisfied": True, "final_eval_set": "x", "frozen_policy_commit": "abc"}
    raw["frozen"] = {"policy_sha256": "0" * 64, "policy_commit": "abc"}
    assert check(write(tmp_path, raw)) == 1


def test_frozen_matching_current_policy_passes(tmp_path):
    raw = json.loads(SHIPPED.read_text())
    p = write(tmp_path, raw)
    raw["frozen"] = {"policy_sha256": policy_hash(Path(p)), "policy_commit": "abc"}
    p = write(tmp_path, raw)
    assert check(p) == 0
    # Any policy-relevant change (here: a threshold) invalidates the frozen evaluation.
    raw["profiles"]["wideband"]["speaker_accept"] += 0.001
    assert check(write(tmp_path, raw)) == 1


def test_corrupted_calibration_is_refused(tmp_path):
    raw = json.loads(SHIPPED.read_text())
    raw["profiles"]["wideband"]["speaker_reject"] = 0.99  # above accept
    assert check(write(tmp_path, raw)) == 1
    raw = json.loads(SHIPPED.read_text())
    for det in raw["profiles"]["wideband"].get("spoof", {}).values():
        det["clear"] = 1.0
        det["flag"] = 0.5
    if "spoof" in raw["profiles"]["wideband"]:
        assert check(write(tmp_path, raw)) == 1
