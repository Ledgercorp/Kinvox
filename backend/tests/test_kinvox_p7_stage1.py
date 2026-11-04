"""Phase 7 Stage 1 tests: Wilson confidence-bound mathematics, Phase 7 trial role
allocation (`roles7` / `allocate_counts`), pre-freeze evaluation partition safeguards
(`validate_partition_plan` / `write_freeze7`), and CI workflow enforcement.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from kinvox_ml.p7 import freeze7, gen7

REPO_ROOT = Path(__file__).resolve().parents[2]
P6_PARTITION_PATH = REPO_ROOT / "docs" / "eval" / "phase6" / "final_partition.json"


# --------------------------------------------------------------------------- helpers


def _make_valid_plan(
    corpora: tuple[str, ...] = ("corpus_alpha", "corpus_beta"),
    speakers_per_corpus: int = 80,
    clips_per_speaker: int = 6,
    nonclone_per_family: int = 390,
) -> dict:
    """Build a synthetic, self-consistent evaluation partition plan using `gen7.roles7`."""
    recs = []
    for c in corpora:
        for s_idx in range(1, speakers_per_corpus + 1):
            spk = f"{c}:spk{s_idx:03d}"
            for c_idx in range(clips_per_speaker):
                recs.append({
                    "speaker": spk,
                    "clip_id": f"{spk}:clip{c_idx:02d}",
                    "corpus": c,
                    "label": "bonafide",
                })
    ro = gen7.roles7(recs)
    speakers_by_c = {
        c: sorted(s for s in ro if s.startswith(f"{c}:"))
        for c in corpora
    }
    all_speakers = sorted(ro)

    # Assign 4 conditions (clean + telephone + voip + noise/room) to each trial clip
    cond_cycle = [
        ["clean", "g711u", "g722", "babble15"],
        ["clean", "gsm", "opus12", "room_real"],
        ["clean", "g711a", "opus_nb8", "speakerphone"],
    ]
    trial_conditions = {}
    idx = 0
    for s in all_speakers:
        for r in ro[s]["trial"]:
            trial_conditions[r["clip_id"]] = list(cond_cycle[idx % len(cond_cycle)])
            idx += 1

    # 50 targets * 8 lines = 400 clips for triaan_vc (>= 381 Wilson 0-error min for X2 <= 1%)
    targets = all_speakers[:50]
    plan = {
        "corpora": list(corpora),
        "speakers": speakers_by_c,
        "roles": {
            s: {k: [x["clip_id"] for x in v] for k, v in ro[s].items()}
            for s in all_speakers
        },
        "trial_conditions": trial_conditions,
        "attack_targets": {
            "triaan_vc": targets,
            "knnvc": targets[:30],
            "freevc": targets[20:50],
            "knnvc_rt": targets[:40],
            "challenge": targets[:40],
        },
        "attack_plan": {
            "triaan_vc": 8,
            "knnvc": 8,
            "freevc": 8,
            "knnvc_rt": 160,
            "challenge": 160,
            "toucan": nonclone_per_family,
            "overflow": nonclone_per_family,
            "neuralhmm": nonclone_per_family,
        },
    }
    # One explicit planned channel for every clone attempt. These entries are
    # planning evidence, not proof of generated or recorded audio.
    conditions = ("clean", "g711u", "g722", "babble15", "room_real")
    assignments = []
    for fam in ("triaan_vc", "knnvc", "freevc", "knnvc_rt", "challenge"):
        fam_targets = plan["attack_targets"][fam]
        n = plan["attack_plan"][fam]
        if fam in ("knnvc_rt", "challenge"):
            pairs = [(fam_targets[i % len(fam_targets)], i) for i in range(n)]
        else:
            pairs = [(spk, i) for spk in fam_targets for i in range(n)]
        for idx, (spk, attempt_index) in enumerate(pairs):
            assignments.append({"family": fam, "speaker": spk,
                                "attempt_index": attempt_index,
                                "condition": conditions[idx % len(conditions)]})
    plan["clone_condition_assignments"] = assignments
    body = json.dumps(plan, sort_keys=True)
    plan["partition_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    return plan


def _rehash(plan: dict) -> dict:
    body = {k: v for k, v in plan.items() if k != "partition_sha256"}
    plan["partition_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
    return plan


# --------------------------------------------------------------------------- 1. Direct Wilson confidence mathematics


def test_wilson_confidence_math_is_computed_directly_and_matches_metrics():
    """Verify Wilson intervals and minimum sample counts are derived mathematically, not hardcoded."""
    # Exact match with kinvox_ml/evaluation/metrics.py formula: z^2 / (60 + z^2) = 3.8416 / 63.8416
    lo, hi = freeze7.wilson(0, 60)
    assert lo == 0.0 and abs(hi - (1.96 ** 2) / (60 + 1.96 ** 2)) < 1e-12  # 0.060174 > 1.0%

    # For k = 0 and upper bound u = 0.01 (1%), z = 1.96:
    # n >= z^2 * (1 - u) / u = 3.8416 * 99 = 380.3184 -> n = 381
    n_f2 = freeze7.min_samples_for_upper_bound(0.01, k=0)
    assert n_f2 == 381
    assert freeze7.wilson(0, 380)[1] > 0.01
    assert freeze7.wilson(0, 381)[1] <= 0.01

    # For k = 0 and upper bound u = 0.05 (5%), z = 1.96:
    # n >= 3.8416 * 19 = 72.9904 -> n = 73
    n_5pct = freeze7.min_samples_for_upper_bound(0.05, k=0)
    assert n_5pct == 73
    assert freeze7.wilson(0, 72)[1] > 0.05
    assert freeze7.wilson(0, 73)[1] <= 0.05

    # For k > 0 (e.g., R2 in Phase 6 had k = 3 failures in n = 163 -> 5.26% > 5.0%):
    assert freeze7.wilson(3, 163)[1] > 0.05
    n_r2_k3 = freeze7.min_samples_for_upper_bound(0.05, k=3)
    assert n_r2_k3 == 173
    assert freeze7.wilson(3, 172)[1] > 0.05
    assert freeze7.wilson(3, 173)[1] <= 0.05

    # Lower bound symmetry: wilson(n - m, n)[0] >= min_lower <=> wilson(m, n)[1] <= 1 - min_lower
    for min_lo, misses in ((0.90, 0), (0.80, 0), (0.85, 2), (0.75, 5)):
        n_lo = freeze7.min_samples_for_lower_bound(min_lo, misses=misses)
        assert freeze7.wilson(n_lo - misses, n_lo)[0] >= min_lo
        if n_lo - 1 >= misses and n_lo > 1:
            assert freeze7.wilson((n_lo - 1) - misses, n_lo - 1)[0] < min_lo


def test_impossible_wilson_targets_and_invalid_inputs_are_rejected():
    """Targets <= 0, >= 1, NaN/Inf, negative k/n, or non-positive z must raise ValueError."""
    for bad_target in (0.0, -0.05, 1.0, 1.2, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="impossible Wilson"):
            freeze7.min_samples_for_upper_bound(bad_target)
        with pytest.raises(ValueError, match="impossible Wilson"):
            freeze7.min_samples_for_lower_bound(bad_target)
        with pytest.raises(ValueError, match="impossible Wilson"):
            freeze7.max_failures_for_upper_bound(100, bad_target)
        with pytest.raises(ValueError, match="impossible Wilson"):
            freeze7.min_successes_for_lower_bound(100, bad_target)

    with pytest.raises(ValueError, match="invalid Binomial"):
        freeze7.wilson(-1, 10)
    with pytest.raises(ValueError, match="invalid Binomial"):
        freeze7.wilson(11, 10)
    with pytest.raises(ValueError, match="k must be >= 0"):
        freeze7.min_samples_for_upper_bound(0.05, k=-1)
    with pytest.raises(ValueError, match="misses must be >= 0"):
        freeze7.min_samples_for_lower_bound(0.90, misses=-1)
    with pytest.raises(ValueError, match="z must be positive"):
        freeze7.wilson(1, 10, z=0.0)


def test_max_failures_and_min_successes_boundaries():
    # At n = 60, max_upper = 0.01 is impossible even with k = 0 failures -> returns -1
    assert freeze7.max_failures_for_upper_bound(60, 0.01) == -1
    # At n = 381, k = 0 passes (<= 0.01), k = 1 fails
    assert freeze7.max_failures_for_upper_bound(381, 0.01) == 0
    # At n = 163, max_upper = 0.05 allows at most k = 2 failures (k = 3 gives 0.0526)
    assert freeze7.max_failures_for_upper_bound(163, 0.05) == 2
    # Lower bound: at n = 10, min_lower = 0.90 is impossible even with 10/10 successes -> returns None
    assert freeze7.min_successes_for_lower_bound(10, 0.90) is None
    min_k = freeze7.min_successes_for_lower_bound(300, 0.90)
    assert min_k is not None
    assert freeze7.wilson(min_k, 300)[0] >= 0.90
    assert freeze7.wilson(min_k - 1, 300)[0] < 0.90


# --------------------------------------------------------------------------- 2. Phase 7 trial allocation (EARS 6-clip starvation fix)


def test_roles7_prevents_six_clip_speaker_starvation_and_keeps_roles_disjoint():
    """Verify that 6-clip speakers (like EARS in Phase 6) receive 2 enrol, 2 ref, and 2 trial clips."""
    assert gen7.allocate_counts(6) == (2, 2, 2)
    assert gen7.allocate_counts(5) == (2, 2, 1)
    assert gen7.allocate_counts(7) == (3, 2, 2)
    assert gen7.allocate_counts(8) == (3, 3, 2)
    assert gen7.allocate_counts(20) == (3, 3, 14)   # CREMA-D 20-clip speakers still get 3 enrol, 3 ref, 14 trial
    assert gen7.allocate_counts(4) == (2, 2, 0)     # < 5 clips cannot satisfy all 3 disjoint roles -> 0 trials

    # Simulate Phase 6 EARS (105 speakers with 6 clips, 1 speaker with 2 clips) + CREMA-D (91 speakers with 20 clips)
    recs = []
    for i in range(1, 106):
        spk = f"ears:p{i:03d}"
        for c in range(6):
            recs.append({"speaker": spk, "clip_id": f"{spk}:c{c}", "corpus": "ears"})
    for c in range(2):
        recs.append({"speaker": "ears:p106", "clip_id": f"ears:p106:c{c}", "corpus": "ears"})
    for i in range(1, 92):
        spk = f"crema_d:{1000 + i}"
        for c in range(20):
            recs.append({"speaker": spk, "clip_id": f"{spk}:c{c}", "corpus": "crema_d"})

    ro = gen7.roles7(recs)
    summary = gen7.summarize_roles7(ro)

    # All 105 6-clip EARS speakers now have 2 trial clips (210 trial clips total = 840 trial windows at 4 conds/clip!)
    assert summary["by_corpus"]["ears"]["speakers_with_trials"] == 105
    assert summary["by_corpus"]["ears"]["trial_clips"] == 210
    assert summary["by_corpus"]["ears"]["speakers_starved"] == 1
    assert summary["starved_speakers"] == ["ears:p106"]

    # CREMA-D keeps 91 speakers with 14 trial clips each (1,274 trial clips)
    assert summary["by_corpus"]["crema_d"]["speakers_with_trials"] == 91
    assert summary["by_corpus"]["crema_d"]["trial_clips"] == 1274

    # Determinism & strict role disjointness for every speaker
    assert ro == gen7.roles7(list(reversed(recs)))
    for spk, r in ro.items():
        e_ids = {x["clip_id"] for x in r["enrol"]}
        r_ids = {x["clip_id"] for x in r["ref"]}
        t_ids = {x["clip_id"] for x in r["trial"]}
        assert not (e_ids & r_ids) and not (e_ids & t_ids) and not (r_ids & t_ids), spk


def test_roles7_rejects_duplicate_clip_ids_and_malformed_records():
    with pytest.raises(ValueError, match="duplicate clip_id"):
        gen7.roles7([
            {"speaker": "a:1", "clip_id": "dup"},
            {"speaker": "a:2", "clip_id": "dup"},
        ])
    with pytest.raises(ValueError, match="missing 'speaker' or 'clip_id'"):
        gen7.roles7([{"speaker": "a:1"}])


# --------------------------------------------------------------------------- 3. Pre-freeze validation on actual Phase 6 partition & failure modes


def test_validate_partition_catches_actual_phase6_ears_starvation_and_f2_impossibility():
    """Verify `validate_partition_plan` detects every structural and statistical flaw in
    the committed Phase 6 `docs/eval/phase6/final_partition.json` without modifying it."""
    p6_plan = json.loads(P6_PARTITION_PATH.read_text())
    rep = freeze7.validate_partition_plan(p6_plan)
    assert not rep.ok
    # 1. EARS trial starvation (106/106 speakers have 0 trial clips)
    assert rep.corpus_summary["ears"]["speakers_with_trials"] == 0
    assert rep.corpus_summary["ears"]["trial_windows"] == 0
    assert any("corpus[ears]: 106/106 speaker(s) have 0 trial clips" in e for e in rep.errors)
    # 2. Unattackable target ears:p090 (0 ref clips) included in attack_targets
    assert any("ears:p090" in e for e in rep.errors)
    # 3. D1 insufficient data on EARS
    assert not rep.row_feasibility["D1"]["ok"]
    # 4. F1 and X3 have only 91 genuine calls (< 100 bar minimum)
    assert rep.row_feasibility["F1"]["planned_samples"] == 91
    assert not rep.row_feasibility["F1"]["ok"]
    assert not rep.row_feasibility["X3"]["ok"]
    # 5. F2 has only 60 automation calls, whose 0-error Wilson upper bound is 6.02% > 1.0% (needs >= 381)
    assert rep.row_feasibility["F2"]["planned_samples"] == 60
    assert rep.row_feasibility["F2"]["wilson_zero_error_min_samples"] == 381
    assert not rep.row_feasibility["F2"]["ok"]
    assert any("row[F2]" in e and "mathematically impossible" in e for e in rep.errors)


def test_valid_phase7_partition_passes_all_pre_freeze_checks():
    plan = _make_valid_plan()
    rep = freeze7.validate_partition_plan(plan)
    assert rep.ok, rep.errors
    assert rep.errors == []
    for c in ("corpus_alpha", "corpus_beta"):
        assert rep.corpus_summary[c]["speakers_with_trials"] == 80
        assert rep.corpus_summary[c]["speakers_starved"] == 0
        assert rep.corpus_summary[c]["trial_windows"] == 80 * 2 * 4  # 640 >= 300
    for row_id, rinfo in rep.row_feasibility.items():
        assert rinfo["ok"], f"{row_id} failed: {rinfo}"


def test_validate_partition_rejects_inadequate_samples_and_missing_trial_speakers():
    # Too few speakers per corpus (20 < 30) and too few non-cloning clips for F2 (60 clips -> 20 calls < 381)
    plan = _make_valid_plan(speakers_per_corpus=20, clips_per_speaker=6, nonclone_per_family=20)
    rep = freeze7.validate_partition_plan(plan)
    assert not rep.ok
    assert any("only 20 speakers with trial clips (requires >= 30)" in e for e in rep.errors)
    assert any("only 160 trial windows (requires >= 300 for D1)" in e for e in rep.errors)
    assert any("row[F2]" in e and "mathematically impossible" in e for e in rep.errors)


def test_validate_partition_rejects_overlapping_roles_duplicate_speakers_and_dev_leakage():
    plan = _make_valid_plan()
    spk = "corpus_alpha:spk001"
    # 1. Overlap enrol and trial within a speaker
    plan_overlap = copy.deepcopy(plan)
    plan_overlap["roles"][spk]["trial"].append(plan_overlap["roles"][spk]["enrol"][0])
    _rehash(plan_overlap)
    rep1 = freeze7.validate_partition_plan(plan_overlap)
    assert not rep1.ok and any("overlapping roles" in e for e in rep1.errors)

    # 2. Cross-speaker duplicate clip ID
    plan_dup_clip = copy.deepcopy(plan)
    plan_dup_clip["roles"]["corpus_alpha:spk002"]["trial"][0] = plan_dup_clip["roles"][spk]["enrol"][0]
    _rehash(plan_dup_clip)
    rep2 = freeze7.validate_partition_plan(plan_dup_clip)
    assert not rep2.ok and any("shared across speakers" in e for e in rep2.errors)

    # 3. Overlap with development speakers
    rep3 = freeze7.validate_partition_plan(plan, dev_speakers={spk})
    assert not rep3.ok and any("overlap with development split" in e for e in rep3.errors)

    # 4. Forbidden historical development corpus used in final partition
    plan_dev_corp = copy.deepcopy(plan)
    plan_dev_corp["corpora"].append("vctk56")
    plan_dev_corp["speakers"]["vctk56"] = []
    _rehash(plan_dev_corp)
    rep4 = freeze7.validate_partition_plan(plan_dev_corp)
    assert not rep4.ok and any("development/historical corpora cannot be used" in e for e in rep4.errors)

    # 5. Tampered partition_sha256
    plan_bad_hash = copy.deepcopy(plan)
    plan_bad_hash["partition_sha256"] = "0" * 64
    rep5 = freeze7.validate_partition_plan(plan_bad_hash)
    assert not rep5.ok and any("partition_sha256 mismatch" in e for e in rep5.errors)


def test_validate_partition_rejects_impossible_custom_confidence_bound():
    plan = _make_valid_plan()
    bad_spec = freeze7.BarRowSpec("Z_IMPOSSIBLE", "Impossible 0% upper bound", "upper", 0.0, 100, 0, "clips")
    rep = freeze7.validate_partition_plan(plan, custom_bar_specs={"Z_IMPOSSIBLE": bad_spec})
    assert not rep.ok
    assert any("bar_spec[Z_IMPOSSIBLE]" in e and "impossible Wilson" in e for e in rep.errors)


# --------------------------------------------------------------------------- 4. Freeze guard (refuses invalid data, enforces one-shot)


def test_write_freeze7_refuses_invalid_partition_and_succeeds_on_valid_partition(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze7, "FROZEN7", tmp_path / "FROZEN7.json")
    monkeypatch.setattr(freeze7, "STARTED7", tmp_path / "FINAL_STARTED7.json")
    monkeypatch.setattr(freeze7, "FINAL_GEN7", tmp_path / "final_gen")
    monkeypatch.setattr(freeze7, "REPO", tmp_path)
    bar = tmp_path / "docs" / "KINVOX_CM_SECURITY_BAR_PHASE7.md"
    bar.parent.mkdir()
    bar.write_text("# Phase 7 security bar, test fixture\n")

    # 1. Attempt to freeze the invalid Phase 6 partition -> refused with ValueError
    with pytest.raises(ValueError, match="refusing to freeze invalid evaluation partition"):
        freeze7.write_freeze7(P6_PARTITION_PATH, require_clean_git=False)
    assert not (tmp_path / "FROZEN7.json").exists()

    # 2. Write a valid Phase 7 partition to tmp_path and freeze it
    valid_path = tmp_path / "valid_partition7.json"
    valid_path.write_text(json.dumps(_make_valid_plan()))

    # Before freezing, require_frozen7 and start_final7 must refuse
    with pytest.raises(PermissionError, match="not frozen"):
        freeze7.require_frozen7(valid_path)
    with pytest.raises(PermissionError, match="not frozen"):
        freeze7.start_final7(valid_path)

    # If final generator output already exists before freeze -> refused
    (tmp_path / "final_gen" / "triaan_vc").mkdir(parents=True)
    (tmp_path / "final_gen" / "triaan_vc" / "000.wav").write_bytes(b"RIFF")
    with pytest.raises(PermissionError, match="must precede final generation"):
        freeze7.write_freeze7(valid_path, require_clean_git=False)
    (tmp_path / "final_gen" / "triaan_vc" / "000.wav").unlink()

    # Freeze succeeds once
    out = freeze7.write_freeze7(valid_path, require_clean_git=False)
    assert out == tmp_path / "FROZEN7.json" and out.exists()

    # Second freeze is refused
    with pytest.raises(PermissionError, match="only be frozen once"):
        freeze7.write_freeze7(valid_path, require_clean_git=False)

    # One-shot final start succeeds once, refuses a second start
    rec = freeze7.start_final7(valid_path)
    assert rec["policy_sha256"] == freeze7.policy_hash7(valid_path)
    with pytest.raises(PermissionError, match="already started"):
        freeze7.start_final7(valid_path)

    # Modifying the partition file after the freeze invalidates the policy hash
    tampered = _make_valid_plan(nonclone_per_family=400)
    valid_path.write_text(json.dumps(tampered))
    with pytest.raises(PermissionError, match="changed after the freeze"):
        freeze7.require_frozen7(valid_path)


# --------------------------------------------------------------------------- 5. CI workflow & historical Phase 5 / Phase 6 invariants


def test_ci_workflow_enforces_hard_gates_and_phase6_freeze_check():
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    text = ci_path.read_text()
    assert "python -m scripts.check_calibration app/authn/calibration.json" in text
    assert "python -m scripts.check_hard_gates" in text
    assert "python -m kinvox_ml.p6.freeze6 check" in text
    assert "matches FROZEN6.json" in text


def test_phase5_and_phase6_frozen_artifacts_remain_untouched():
    from kinvox_ml.freeze import policy_hash as p5_hash
    from kinvox_ml.p6.freeze6 import FROZEN as FROZEN6, policy_hash as p6_hash

    frozen5 = json.loads((REPO_ROOT / "backend" / "kinvox_ml" / "FROZEN.json").read_text())
    assert p5_hash() == frozen5["policy_sha256"]

    frozen6 = json.loads(FROZEN6.read_text())
    assert p6_hash() == frozen6["policy_sha256"] == "676dcf4cf8c9a079bdc850b07df0e50421da96a9084508257b4b23860b17192a"

    cal = json.loads((REPO_ROOT / "backend" / "app" / "authn" / "calibration.json").read_text())
    assert all(p.get("clone_resistance_validated") is False for p in cal["profiles"].values())

# --------------------------------------------------------------------------- Independent review regressions (2026-11-03)


def test_phase6_scored_final_corpora_cannot_be_reused_in_phase7_final():
    """Phase 6 FINAL corpora are development data in Phase 7, even if renamed as fresh plans."""
    for historical_final_corpus in ("crema_d", "ears"):
        plan = _make_valid_plan(corpora=("corpus_alpha", historical_final_corpus))
        report = freeze7.validate_partition_plan(plan)
        assert not report.ok, f"reused {historical_final_corpus} unexpectedly passed as fresh FINAL"
        assert any(historical_final_corpus in error and "corpora:" in error for error in report.errors)


def test_phase7_check_command_fails_closed_when_freeze_is_missing(tmp_path, monkeypatch):
    """A missing freeze must not be reported as a successful CLI check."""
    monkeypatch.setattr(freeze7, "FROZEN7", tmp_path / "FROZEN7.json")
    assert freeze7.main(["check"]) != 0


# --------------------------------------------------------------------------- Stage 1 follow-up hardening: regression reproductions


def test_declared_automation_calls_cannot_exceed_planned_clip_capacity():
    plan = _make_valid_plan(nonclone_per_family=20)
    plan.setdefault("planned_counts", {})["automation_calls"] = 381
    _rehash(plan)
    report = freeze7.validate_partition_plan(plan)
    assert not report.ok
    assert any("automation_calls" in err and "capacity" in err for err in report.errors)
    assert report.row_feasibility["F2"]["planned_samples"] <= 20


def test_declared_genuine_calls_cannot_exceed_actual_trial_speakers():
    plan = _make_valid_plan()
    plan.setdefault("planned_counts", {})["genuine_calls"] = 9999
    _rehash(plan)
    report = freeze7.validate_partition_plan(plan)
    assert not report.ok
    assert any("genuine_calls" in err and "capacity" in err for err in report.errors)
    assert report.row_feasibility["F1"]["planned_samples"] <= 160


def test_clone_channel_coverage_requires_explicit_assignments_for_each_attempt():
    plan = _make_valid_plan()
    assert freeze7.validate_partition_plan(plan).ok

    # Aggregated total is sufficient, but all clones in one channel is not.
    one_group = copy.deepcopy(plan)
    for item in one_group["clone_condition_assignments"]:
        item["condition"] = "clean"
    _rehash(one_group)
    rep = freeze7.validate_partition_plan(one_group)
    assert not rep.ok and any("A5" in e for e in rep.errors)

    # A missing assignment cannot be replaced by an optimistic equal split.
    one_missing = copy.deepcopy(plan)
    one_missing["clone_condition_assignments"].pop()
    _rehash(one_missing)
    rep = freeze7.validate_partition_plan(one_missing)
    assert not rep.ok and any("clone_condition_assignments" in e for e in rep.errors)

    # Reusing a sample identity is forbidden.
    duplicate = copy.deepcopy(plan)
    duplicate["clone_condition_assignments"][1] = duplicate["clone_condition_assignments"][0]
    _rehash(duplicate)
    rep = freeze7.validate_partition_plan(duplicate)
    assert not rep.ok and any("duplicate" in e and "clone_condition" in e for e in rep.errors)


def test_phase7_freeze_requires_security_bar_and_partition_for_check(tmp_path, monkeypatch):
    monkeypatch.setattr(freeze7, "REPO", tmp_path)
    monkeypatch.setattr(freeze7, "FROZEN7", tmp_path / "FROZEN7.json")
    monkeypatch.setattr(freeze7, "STARTED7", tmp_path / "FINAL_STARTED7.json")
    monkeypatch.setattr(freeze7, "FINAL_GEN7", tmp_path / "final_gen")
    partition = tmp_path / "p7-partition.json"
    partition.write_text(json.dumps(_make_valid_plan()))

    # A missing bar is not a valid hash input and cannot be silently hashed.
    with pytest.raises(FileNotFoundError, match="SECURITY_BAR_PHASE7"):
        freeze7.policy_hash7(partition)
    with pytest.raises(FileNotFoundError, match="SECURITY_BAR_PHASE7"):
        freeze7.write_freeze7(partition, require_clean_git=False)

    bar = tmp_path / "docs" / "KINVOX_CM_SECURITY_BAR_PHASE7.md"
    bar.parent.mkdir()
    bar.write_text("Phase 7 bar - fixture only\n")
    freeze7.write_freeze7(partition, require_clean_git=False)
    assert freeze7.main(["check", str(partition)]) == 0
    assert freeze7.main(["check"]) != 0
    with pytest.raises((TypeError, ValueError), match="partition"):
        freeze7.require_frozen7()

    # A policy bar change invalidates the historical freeze fingerprint.
    bar.write_text("Phase 7 bar - tampered fixture\n")
    assert freeze7.main(["check", str(partition)]) != 0
