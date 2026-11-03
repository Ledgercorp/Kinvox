"""The calibration guard refuses unsafe calibration; frozen-hash mismatch is advisory only."""

import json
from pathlib import Path

from app.authn.freeze import policy_hash
from scripts.check_calibration import main as check

SHIPPED = Path("app/authn/calibration.json")


def write(tmp_path, raw):
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(raw))
    return str(p)


def test_shipped_calibration_hard_ok_and_is_conservative(capsys):
    # Shipped file has a Phase 4 frozen-hash mismatch → advisory known-fail, hard exit 0.
    assert check(str(SHIPPED)) == 0
    out = capsys.readouterr().out
    assert "KNOWN-FAIL (advisory)" in out
    raw = json.loads(SHIPPED.read_text())
    assert not any(p.get("clone_resistance_validated") for p in raw["profiles"].values())


def test_enabling_likely_authentic_without_bar_is_hard_refused(tmp_path, capsys):
    raw = json.loads(SHIPPED.read_text())
    raw["profiles"]["wideband"]["clone_resistance_validated"] = True
    assert check(write(tmp_path, raw)) == 1
    out = capsys.readouterr().out
    assert "clone_resistance_validated must be false" in out


def test_enabling_with_bar_but_stale_freeze_is_hard_refused(tmp_path):
    raw = json.loads(SHIPPED.read_text())
    raw["profiles"]["wideband"]["clone_resistance_validated"] = True
    raw["provenance"]["security_bar"] = {
        "satisfied": True,
        "final_eval_set": "x",
        "frozen_policy_commit": "abc",
    }
    raw["frozen"] = {"policy_sha256": "0" * 64, "policy_commit": "abc"}
    assert check(write(tmp_path, raw)) == 1


def test_both_profiles_crv_true_is_hard_fail(tmp_path, capsys):
    raw = json.loads(SHIPPED.read_text())
    for name in raw["profiles"]:
        raw["profiles"][name]["clone_resistance_validated"] = True
    assert check(write(tmp_path, raw)) == 1
    out = capsys.readouterr().out
    assert out.count("clone_resistance_validated must be false") >= 2


def test_frozen_mismatch_alone_is_advisory_not_hard(tmp_path, capsys):
    raw = json.loads(SHIPPED.read_text())
    p = write(tmp_path, raw)
    raw["frozen"] = {"policy_sha256": policy_hash(Path(p)), "policy_commit": "abc"}
    p = write(tmp_path, raw)
    assert check(p) == 0
    # Any policy-relevant change invalidates the frozen evaluation → advisory only.
    raw["profiles"]["wideband"]["speaker_accept"] += 0.001
    assert check(write(tmp_path, raw)) == 0
    out = capsys.readouterr().out
    assert "KNOWN-FAIL (advisory)" in out


def test_corrupted_calibration_is_hard_refused(tmp_path):
    raw = json.loads(SHIPPED.read_text())
    raw["profiles"]["wideband"]["speaker_reject"] = 0.99  # above accept
    assert check(write(tmp_path, raw)) == 1
    raw = json.loads(SHIPPED.read_text())
    for det in raw["profiles"]["wideband"].get("spoof", {}).values():
        det["clear"] = 1.0
        det["flag"] = 0.5
    if "spoof" in raw["profiles"]["wideband"]:
        assert check(write(tmp_path, raw)) == 1
