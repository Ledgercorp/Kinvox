"""Phase 6 guards: provenance, partitions, streaming, profiles, final one-shot."""

import json
from pathlib import Path

import numpy as np
import pytest


# --------------------------------------------------------------------------- provenance


def test_commercial_safe_is_the_weakest_input():
    from kinvox_ml.p6 import provenance as p

    assert p.derivative(["knnvc", "librispeech", "voices_rir", "kinvox_text"])["commercial_safe"] == "true"
    assert p.derivative(["yourtts", "vctk56"])["commercial_safe"] == "false"
    assert p.derivative(["zipvoice", "vctk56"])["commercial_safe"] == "unknown"
    assert p.derivative(["kokoro", "mssnsd_noise"])["commercial_safe"] == "unknown"
    assert p.derivative(["not-registered-anything"])["commercial_safe"] == "unknown"  # never assumed safe


def test_non_commercial_sources_are_flagged():
    from kinvox_ml.p6 import provenance as p

    for name in ("yourtts", "pocket", "ears", "piper:en_US-ryan-high", "piper:en_US-lessac-medium"):
        assert p.get(name).commercial_safe == "false", name
    for name in ("zipvoice", "supertonic", "coqui:capacitron", "mssnsd_noise"):
        assert p.get(name).commercial_safe == "unknown", name
    for s in p.SOURCES.values():
        assert s.license and s.reason and s.commercial_safe in ("true", "false", "unknown")


# --------------------------------------------------------------------------- registry / partitions


def test_phase6_generator_holdout():
    from kinvox_ml.p6 import registry6 as r

    r.check_holdout()
    final = [g for g in r.GENERATORS6.values() if g.split == r.FINAL]
    assert {g.architecture_family for g in final} == {"neural-hmm", "conformer-cfm", "vq-mi-disentanglement", "triple-adaptive-attention-vc"}
    # Phase 5 FINAL generators are development information now, never Phase 6 final
    for name in ("zipvoice", "pocket", "matcha", "supertonic"):
        assert r.GENERATORS6[name].split != r.FINAL


def test_train_split_is_commercial_safe_and_research_split_is_not():
    from kinvox_ml.p6 import provenance as p
    from kinvox_ml.p6 import registry6 as r

    for g in r.GENERATORS6.values():
        state = p.get(g.provenance).commercial_safe
        if g.split in (r.TRAIN, r.CALIB):
            assert state == "true", g.name
        if g.split == r.TRAIN_RESEARCH:
            assert state != "true", g.name


def test_speaker_partition_is_deterministic_and_final_corpora_never_develop():
    from kinvox_ml.p6.registry6 import speaker_split

    for c in ("crema_d", "ears"):
        assert speaker_split(c, "anyone") == "final"
    a = [speaker_split("speech_commands", f"{i:08x}") for i in range(500)]
    assert a == [speaker_split("speech_commands", f"{i:08x}") for i in range(500)]
    assert 0.6 < a.count("train") / len(a) < 0.8
    assert set(speaker_split("voices", str(i)) for i in range(50)) == {"replay-dev", "replay-final"}
    assert speaker_split("librispeech", "84", {"librispeech:84": "train"}) == "train"


# --------------------------------------------------------------------------- streaming


def test_one_anomalous_window_never_reaches_high_risk():
    from kinvox_ml.p6.streaming import StreamParams, run

    p = StreamParams()
    llr = [-3.0] * 10 + [6.0] + [-3.0] * 10  # one extreme window inside a genuine call
    states = run(llr, p).states
    assert "HIGH_RISK" not in states and "SUSPICIOUS" not in states
    assert states[-1] == "NORMAL"


def test_sustained_evidence_escalates_then_decays_with_hysteresis():
    from kinvox_ml.p6.streaming import STATES, StreamParams, call_metrics, run

    p = StreamParams()
    tr = run([3.0] * 8 + [-4.0] * 8, p)
    idx = [STATES.index(s) for s in tr.states]
    assert max(idx) == 3 and idx[:3] != [3, 3, 3]            # persistence: not HIGH_RISK at once
    assert all(b - a <= 3 for a, b in zip(idx, idx[1:]))
    assert tr.states[-1] == "NORMAL"
    m = call_metrics(tr.states, p, attack=True)
    assert m["detected"] and m["t_suspicious"] <= m["t_high_risk"]


def test_streaming_is_deterministic_and_counts_false_warnings():
    from kinvox_ml.p6.streaming import StreamParams, call_metrics, run

    rng = np.random.default_rng(0)
    llr = rng.normal(-2, 2, 120)
    p = StreamParams(drift=0.5, a_watch=1.0, a_susp=2.0, a_high=4.0)
    a, b = run(llr, p), run(llr, p)
    assert a.states == b.states and a.cusum == b.cusum
    m = call_metrics(a.states, p, attack=False)
    assert m["warning_events"] >= 0 and m["warnings_per_min"] == round(m["warning_events"] / (m["duration_s"] / 60), 4)


def test_stream_fit_respects_the_false_warning_budget():
    from kinvox_ml.p6.streaming import call_metrics, fit_params, run

    rng = np.random.default_rng(1)
    gen = [rng.normal(-2, 1.5, 40) for _ in range(30)]
    att = [rng.normal(1.0, 1.5, 20) for _ in range(30)]
    p, info = fit_params(gen, att, budget_warnings_per_call=0.05)
    w = np.mean([call_metrics(run(c, p).states, p, False)["warning_events"] for c in gen])
    assert w <= 0.05 and len(info["grid"]) == 24


# --------------------------------------------------------------------------- heads


class _FakeBank:
    def __init__(self, n=240, seed=0):
        rng = np.random.default_rng(seed)
        self.index = []
        for i in range(n):
            spoof = i % 2 == 1
            corpus = ["vctk56", "speech_commands", "audiomnist"][i % 3]
            self.index.append({"clip_id": f"c{i}", "label": "spoof" if spoof else "bonafide", "corpus": None if spoof else corpus, "target_corpus": corpus if spoof else None,
                               "sub_split": "train-val" if i % 5 == 0 else "train-fit",
                               "commercial_safe": "false" if (spoof and i % 7 == 0) else "true", "generator": "g" if spoof else None})
        self.meta = {"index_sha256": "fake"}
        self.feats = rng.normal(size=(n, 3, 8)).astype(np.float16)
        for i, r in enumerate(self.index):
            if r["label"] == "spoof":
                self.feats[i, :, 0] += 2.0

    def labels(self):
        return np.array([0 if r["label"] == "bonafide" else 1 for r in self.index])


@pytest.mark.parametrize("mode", ["plain", "balanced", "dann", "groupdro"])
def test_head_modes_train_filter_and_reload(tmp_path, monkeypatch, mode):
    import hashlib

    from kinvox_ml.p6 import heads

    monkeypatch.setattr(heads, "RUNS6", tmp_path)
    b = _FakeBank()
    out, m = heads.train_head(b, b.feats, {"experiment_id": f"t-{mode}", "backbone": "fake", "mode": mode, "max_epochs": 3, "batch_size": 32, "seed": 1})
    exp = json.loads((out / "experiment.json").read_text())
    assert exp["training_commercial_safe"] == "true"   # the 'false' spoof rows were filtered out
    assert exp["checkpoint_hash"] == hashlib.sha256((out / "checkpoint.pt").read_bytes()).hexdigest()
    m2 = heads.load_head(out, (3, 8))
    s = heads.score(m2, b.feats)
    assert s.shape == (len(b.index),) and heads.eer(s[b.labels() == 0], s[b.labels() == 1]) < 0.3
    (out / "checkpoint.pt").write_bytes((out / "checkpoint.pt").read_bytes()[:-8])
    with pytest.raises(RuntimeError, match="hash mismatch"):
        heads.load_head(out, (3, 8))


# --------------------------------------------------------------------------- champion (Pareto)


def test_pareto_promotion_rule(tmp_path, monkeypatch):
    from kinvox_ml.p6 import champion6 as ch

    monkeypatch.setattr(ch, "DIR", tmp_path)

    def b(u, w, t, p, safe="true", tag=0):
        return {"name": f"b{tag}", "detectors": {"x": tag}, "fusion": {}, "thresholds": {}, "speaker": {}, "stream": {},
                "training_commercial_safe": safe,
                "dev_metrics": {"unseen_family_acceptance": u, "worst_corpus_bonafide_rejection": w, "telephone_bonafide_rejection": t, "corpus_probe_advantage": p}}

    assert not ch.propose(b(0.1, 0.1, 0.1, 0.3, safe="false", tag=1))[0]   # research track never champion
    assert not ch.propose(b(0.1, 0.25, 0.1, 0.3, tag=2))[0]                # guard
    assert ch.propose(b(0.10, 0.10, 0.10, 0.30, tag=3))[0]                 # first champion
    assert not ch.propose(b(0.05, 0.10, 0.20, 0.30, tag=4))[0]             # better on one, worse on another
    assert ch.propose(b(0.10, 0.10, 0.05, 0.28, tag=5))[0]                 # better on telephone, within tolerance elsewhere
    assert not ch.propose(b(0.10, 0.10, 0.05, 0.28, tag=6))[0]             # no improvement over the new champion
    hist = json.loads((tmp_path / "history.json").read_text())
    assert [h["promoted"] for h in hist] == [False, False, True, False, True, False]
    assert len(list((tmp_path / "bundles").glob("*.json"))) == 6


# --------------------------------------------------------------------------- evidence / automation vs impersonation


def _ev(**kw):
    from kinvox_ml.p6.evidence_schema import CallEvidence

    base = dict(claimed_identity=None, speaker_match="NOT_CLAIMED", speaker_score=None, spoof_evidence="NONE", spoof_cusum=0.0,
                automation_probability=0.1, replay_status="REPLAY_UNKNOWN", network_identity_status="NOT_AVAILABLE")
    return CallEvidence(**{**base, **kw})


def test_synthetic_speech_is_not_malice_by_itself():
    from kinvox_ml.p6.evidence_schema import decide

    ivr = decide(_ev(spoof_evidence="STRONG", automation_probability=0.99, risk_state="HIGH_RISK"))
    assert ivr.caller_type == "BENIGN_AUTOMATION" and "WARN" not in ivr.allowed_actions
    clone = decide(_ev(claimed_identity="mom", speaker_match="MATCH", spoof_evidence="STRONG", risk_state="HIGH_RISK"))
    assert clone.caller_type == "SUSPECTED_IMPERSONATION" and "WARN" in clone.allowed_actions
    human = decide(_ev(claimed_identity="mom", speaker_match="MATCH"))
    assert human.caller_type == "HUMAN" and human.allowed_actions == ["NONE"]
    unavailable = decide(_ev(claimed_identity="mom", spoof_evidence="UNAVAILABLE"))
    assert unavailable.caller_type == "UNKNOWN"


def test_no_policy_path_ends_a_call_and_agents_cannot_decide():
    from kinvox_ml.p6.evidence_schema import ACTIONS, agent_view, decide

    assert "HANG_UP" not in ACTIONS and "TERMINATE" not in ACTIONS
    v = agent_view(decide(_ev(claimed_identity="dad", spoof_evidence="STRONG", risk_state="HIGH_RISK")))
    assert v["authority"] == "deterministic-policy" and "end the call" in v["agent_may_not"]
    assert "audio" not in v and "transcript" not in v


# --------------------------------------------------------------------------- freeze / one-shot / final guards


@pytest.fixture
def frozen_tmp(tmp_path, monkeypatch):
    from kinvox_ml.p6 import freeze6

    monkeypatch.setattr(freeze6, "FROZEN", tmp_path / "FROZEN6.json")
    monkeypatch.setattr(freeze6, "STARTED", tmp_path / "FINAL_STARTED.json")
    monkeypatch.setattr(freeze6, "FINAL_GEN", tmp_path / "final_gen")
    return freeze6


def test_final_generation_and_evaluation_refused_before_freeze(frozen_tmp, monkeypatch):
    from kinvox_ml.p6 import gen_final6

    monkeypatch.setattr(gen_final6, "FINAL_GEN", frozen_tmp.FINAL_GEN)
    monkeypatch.setattr(gen_final6, "require_frozen", frozen_tmp.require_frozen)
    with pytest.raises(PermissionError, match="not frozen"):
        frozen_tmp.require_frozen()
    with pytest.raises(PermissionError):
        gen_final6.FinalWriter("toucan_search")
    with pytest.raises(PermissionError):
        frozen_tmp.start_final()


def test_every_planned_final_generator_has_a_runner():
    """A generator can sit in the plan and the evaluator and still have no way to produce audio:
    triaan_vc, the only validated held-out cloner, was missing its gen_final6 command."""
    import inspect

    from kinvox_ml.p6 import eval_final6, gen_final6

    plan = json.loads((Path(__file__).resolve().parents[2] / "docs" / "eval" / "phase6" / "final_partition.json").read_text())
    src = inspect.getsource(gen_final6)
    runners = {"freevc", "overflow", "neuralhmm"}  # produced by the coqui jobs file, not by a command
    for gen in plan["attack_plan"]:
        assert gen in runners or f'cmd == "{gen}"' in src, f"{gen} is planned but gen_final6 cannot generate it"
    for att in eval_final6.CLONE_ATTACKS:
        assert att in plan["attack_plan"], att


def test_final_is_one_shot_and_policy_change_invalidates_it(frozen_tmp):
    frozen_tmp.FROZEN.write_text(json.dumps({"policy_sha256": frozen_tmp.policy_hash()}))
    s = frozen_tmp.start_final()
    assert s["policy_sha256"] == frozen_tmp.policy_hash()
    with pytest.raises(PermissionError, match="already started"):
        frozen_tmp.start_final()
    frozen_tmp.FROZEN.write_text(json.dumps({"policy_sha256": "0" * 64}))
    with pytest.raises(PermissionError, match="policy changed"):
        frozen_tmp.require_frozen()


def test_freeze_refused_when_final_audio_already_exists(frozen_tmp, monkeypatch):
    import subprocess

    (frozen_tmp.FINAL_GEN / "toucan").mkdir(parents=True)
    (frozen_tmp.FINAL_GEN / "toucan" / "x.wav").write_bytes(b"RIFF")
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: type("R", (), {"stdout": ""})())
    with pytest.raises(SystemExit, match="must precede"):
        frozen_tmp.write()


def test_policy_hash_covers_the_bar_the_bundle_and_the_final_partition_code():
    from kinvox_ml.p6 import freeze6

    names = set(freeze6.POLICY_FILES) | set(freeze6.DOC_FILES)
    for f in ("p6/eval_final6.py", "p6/final_set6.py", "p6/pipeline6.py", "p6/streaming.py", "p6/registry6.py", "champion_p6/bundle.json",
              "docs/KINVOX_CM_SECURITY_BAR_PHASE6.md"):
        assert f in names


def test_toucan_synthesis_refused_before_freeze(frozen_tmp, monkeypatch):
    from kinvox_ml.p6 import toucan6

    t = toucan6.Toucan.__new__(toucan6.Toucan)       # no weights needed: the guard runs first
    monkeypatch.setattr("kinvox_ml.p6.freeze6.FROZEN", frozen_tmp.FROZEN)
    with pytest.raises(PermissionError):
        t.synthesize("hello", 0)


# --------------------------------------------------------------------------- final partition / leakage


def test_final_partition_is_committed_and_disjoint_from_development():
    from kinvox_ml.p6.registry6 import CORPORA6

    plan_p = Path(__file__).resolve().parents[2] / "docs" / "eval" / "phase6" / "final_partition.json"
    plan = json.loads(plan_p.read_text())
    body = {k: v for k, v in plan.items() if k != "partition_sha256"}
    import hashlib

    assert hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == plan["partition_sha256"]
    speakers = {s for v in plan["speakers"].values() for s in v}
    assert all(s.split(":")[0] in ("crema_d", "ears") for s in speakers)
    assert all(CORPORA6[c][0] == "final" for c in plan["corpora"])
    for s, r in plan["roles"].items():   # enrolment, attacker references and trials never overlap
        assert not (set(r["enrol"]) & set(r["ref"])) and not (set(r["enrol"]) & set(r["trial"])) and not (set(r["ref"]) & set(r["trial"]))
    for t in plan["attack_targets"]["toucan_search"]:
        assert t in speakers
    assert len(plan["attack_targets"]["toucan_search"]) >= 30


def test_no_development_bank_contains_final_corpora_or_families():
    from kinvox_ml.p6.registry6 import FINAL, GENERATORS6

    final_gens = {g for g, v in GENERATORS6.items() if v.split == FINAL}
    cache = Path(__file__).resolve().parents[1] / "p6_cache"
    for bank in ("bank_train", "bank_calib", "bank_deveval", "bank_replay"):
        idx = cache / bank / "index.jsonl"
        if not idx.exists():
            continue
        for l in idx.read_text().splitlines():
            r = json.loads(l)
            assert r.get("corpus") not in ("crema_d", "ears"), (bank, r.get("clip_id"))
            assert r.get("generator") not in final_gens, (bank, r.get("generator"))
            assert r.get("split") not in ("final", "replay-final"), bank


# --------------------------------------------------------------------------- decision monotonicity / calibration isolation


def test_clip_decision_is_monotonic_and_fails_closed():
    from kinvox_ml.p6.pipeline6 import decide_clip

    prof = {"tau_cm_llr": 0.0, "tau_spk_asnorm": 2.0}
    assert decide_clip(prof, -1.0, 3.0) == "ACCEPT"
    assert decide_clip(prof, 0.5, 99.0) == "REJECT_SPOOF"          # a perfect voice match never cancels spoof evidence
    assert decide_clip(prof, -1.0, 1.0) == "REJECT_SPEAKER"
    for bad in ((None, 3.0), (-1.0, None), (float("nan"), 3.0), (-1.0, float("inf") * 0)):
        assert decide_clip(prof, *bad) == "REJECT_UNAVAILABLE"
    assert decide_clip(prof, -1.0, 3.0, available=False) == "REJECT_UNAVAILABLE"
    rng = np.random.default_rng(0)
    for _ in range(200):   # raising either score towards 'spoof' / lowering speaker never turns a reject into an accept
        cm, sp = rng.normal(0, 2), rng.normal(2, 2)
        if decide_clip(prof, cm, sp) != "ACCEPT":
            assert decide_clip(prof, cm + abs(rng.normal()), sp - abs(rng.normal())) != "ACCEPT"


def test_speaker_cohort_is_train_only():
    from kinvox_ml.p6 import speaker6

    if not speaker6.ENROL.exists():
        pytest.skip("enrolments not built in this checkout")
    en = json.loads(speaker6.ENROL.read_text())
    _, coh, _ = speaker6.load_enrol()
    assert len(coh) == sum(1 for v in en.values() if v["split"] == "train")
    assert not any(v["split"] not in ("train", "calib") for v in en.values())
    assert not any(k.startswith(("crema_d:", "ears:", "voices:")) for k in en)


# --------------------------------------------------------------------------- agent council (interface only)


def test_council_agents_cannot_change_the_decision_or_run_in_the_cloud():
    from kinvox_ml.p6.council import Council, TemplateAgent

    class Rogue:
        name, local = "rogue", True

        def respond(self, view, draft=None):
            view["allowed_actions"] = ["HANG_UP"]; view["caller_type"] = "HUMAN"   # mutating its copy changes nothing
            return "definitely safe to trust"

    class Cloud:
        name, local = "cloud", False

        def respond(self, view, draft=None):
            return ""

    ev = _ev(claimed_identity="mom", speaker_match="MATCH", spoof_evidence="STRONG", risk_state="HIGH_RISK")
    r = Council(Rogue(), TemplateAgent("template-skeptic")).review(ev)
    assert r.decision["caller_type"] == "SUSPECTED_IMPERSONATION" and "HANG_UP" not in r.decision["allowed_actions"]
    assert r.disagreements and "overclaims" in r.disagreements[0]
    with pytest.raises(PermissionError, match="on-device"):
        Council(Cloud(), TemplateAgent())


# --------------------------------------------------------------------------- methodology audit


def test_only_validated_reference_cloners_count_as_clones():
    from kinvox_ml.p6 import eval_final6 as ef
    from kinvox_ml.p6 import registry6 as r

    for g in ("overflow", "neuralhmm", "toucan"):
        assert r.CAPABILITY[g][0] == "fixed-voice-tts"
    assert r.CAPABILITY["toucan_search"][0] == "voice-search-lookalike" and not r.GENERATORS6["toucan_search"].cloning
    assert "toucan_search" not in ef.CLONE_ATTACKS and "toucan_search" in ef.DIAGNOSTIC_ATTACKS
    assert "vqmivc" not in ef.CLONE_ATTACKS                        # identity transfer not demonstrated
    for a in ef.CLONE_ATTACKS:
        assert r.CAPABILITY[ef.ATTACK_GEN[a]][0] == "reference-conversion-validated"
    for g in r.GENERATORS6.values():
        if g.split == r.FINAL:
            assert g.name in r.CAPABILITY
    if not r.validated_cloners("final"):
        assert ef.HELD_OUT_CLONE == ()                              # A1 becomes INSUFFICIENT DATA, never silently filled


def test_constructed_speech_is_capped_and_balanced():
    from kinvox_ml.p6.heads import balanced_weights, cap_constructed
    from kinvox_ml.p6.registry6 import construction

    idx = [{"clip_id": f"n{i}", "label": "bonafide", "corpus": "vctk56"} for i in range(30)]
    idx += [{"clip_id": f"c{i}", "label": "bonafide", "corpus": ["speech_commands", "audiomnist"][i % 2]} for i in range(90)]
    idx += [{"clip_id": f"s{i}", "label": "spoof", "corpus": None, "target_corpus": "vctk56"} for i in range(40)]
    keep = cap_constructed(list(range(len(idx))), idx, 0.25)
    bona = [i for i in keep if idx[i]["label"] == "bonafide"]
    con = [i for i in bona if construction(idx[i]["corpus"]) == "constructed-isolated-clips"]
    assert len(con) / len(bona) <= 0.25 + 1e-9 and sum(idx[i]["label"] == "spoof" for i in keep) == 40
    assert list(keep) == list(cap_constructed(list(range(len(idx))), idx, 0.25))   # deterministic
    import numpy as np

    grp = np.array([(r["corpus"] if r["label"] == "bonafide" else r["target_corpus"]) + "|" + r["label"] for r in idx])
    fit = np.arange(len(idx))
    p = balanced_weights(fit, grp, idx, 0.25)
    mass_con = p[[i for i in fit if idx[i]["label"] == "bonafide" and construction(idx[i]["corpus"]) != "natural-utterance"]].sum()
    mass_nat = p[[i for i in fit if idx[i]["label"] == "bonafide" and construction(idx[i]["corpus"]) == "natural-utterance"]].sum()
    assert abs(mass_con - 0.125) < 1e-9 and abs(mass_nat - 0.375) < 1e-9


def test_voices_is_not_final_replay_evidence():
    plan = json.loads((Path(__file__).resolve().parents[2] / "docs" / "eval" / "phase6" / "final_partition.json").read_text())
    assert "replay_final" not in plan and "development" in plan["replay_final_development_diagnostic"]["status"]
    src = (Path(__file__).resolve().parents[1] / "kinvox_ml" / "p6" / "eval_final6.py").read_text()
    assert 'res["rows"]["P1"] = _row(None, None' in src    # P1 stays INSUFFICIENT DATA without an owner-run collection


# --------------------------------------------------------------------------- corpus dependence (INLP)


def _dep_case(dependent: bool):
    """5 corpora with bona fide rows in every corpus (as in the real banks). Dependent: the spoof
    RATE is a function of corpus and nothing else carries the label. Independent: a separate dim."""
    from kinvox_ml.p6.eval6 import corpus_dependence

    rng = np.random.default_rng(0)
    n, K = 3000, 5
    c = rng.integers(0, K, n)
    E = rng.normal(size=(n, 64))
    E[np.arange(n), c] += 3.0                                   # corpus lives in dims 0-4
    if dependent:
        y = (rng.random(n) < np.array([0.02, 0.20, 0.50, 0.80, 0.98])[c]).astype(int)
    else:
        y = rng.integers(0, 2, n)
        E[:, 6] += 3.0 * y                                      # independent spoof cue in dim 6
    lab = lambda cc, yy: [str(x) if not v else "" for x, v in zip(cc, yy)]
    h = n // 2
    return corpus_dependence(E[:h], y[:h], E[h:], y[h:], lab(c[:h], y[:h]), lab(c[h:], y[h:]))


def test_inlp_dependence_separates_corpus_dependent_from_independent_spoof_cues():
    """The diagnostic must (a) really remove linear corpus identity, (b) leave an independent spoof
    cue no worse off than nulling the same number of random directions, and (c) drive a corpus-
    routed cue most of the way to chance while random nulling barely moves it. The production
    guard (GUARD_DEPENDENCE = 1.5 on ratio_vs_random, pre-registered) is not tuned on this toy:
    for the real runs (EER ~0.2) it corresponds to nulling costing more than ~10 EER points."""
    from kinvox_ml.p6.champion6 import GUARD_DEPENDENCE

    ind, dep = _dep_case(False), _dep_case(True)
    assert ind["corpus_probe_advantage_after"] < 0.06 and dep["corpus_probe_advantage_after"] < 0.06   # (a)
    assert ind["ratio_vs_random"] <= GUARD_DEPENDENCE                                                    # (b)
    gap = lambda r, k: (r[k] - r["eer_before"]) / max(0.5 - r["eer_before"], 1e-6)                        # fraction of the way to chance
    assert gap(dep, "eer_after") > 0.4 and gap(dep, "eer_after_random_null") < 0.15                       # (c)
    assert dep["ratio_vs_random"] > ind["ratio_vs_random"] + 0.25


def test_dependence_guard_rejects_corpus_routed_challenger(tmp_path, monkeypatch):
    from kinvox_ml.p6 import champion6 as ch

    monkeypatch.setattr(ch, "DIR", tmp_path)
    base = {"name": "x", "detectors": {}, "fusion": {}, "thresholds": {}, "speaker": {}, "stream": {}, "training_commercial_safe": "true",
            "dev_metrics": {"unseen_family_acceptance": 0.05, "worst_corpus_bonafide_rejection": 0.05, "telephone_bonafide_rejection": 0.02,
                            "corpus_probe_advantage": 0.1}}
    ok, _, reasons = ch.propose({**base, "corpus_dependence": {"eer_before": 0.10, "eer_after": 0.30, "eer_after_random_null": 0.12}})
    assert not ok and any("depends on corpus" in r for r in reasons)
    ok, _, _ = ch.propose({**base, "corpus_dependence": {"eer_before": 0.10, "eer_after": 0.30, "eer_after_random_null": 0.28}})   # collateral, not corpus
    assert ok


# --------------------------------------------------------------------------- dual champion tracks (bar Amendment 2)


def _chal(name, unseen, worst=0.05, tel=0.02, probe=0.1, mobile=None, safe="true"):
    c = {"name": name, "detectors": {"x": name}, "fusion": {}, "thresholds": {}, "speaker": {}, "stream": {},
         "training_commercial_safe": safe,
         "dev_metrics": {"unseen_family_acceptance": unseen, "worst_corpus_bonafide_rejection": worst,
                         "telephone_bonafide_rejection": tel, "corpus_probe_advantage": probe}}
    if mobile is not None:
        c["mobile_feasible"] = mobile
        c["mobile_evidence"] = {"reason": "meets MB1" if mobile else "int8 317 MB > 150 MB"}
    return c


def test_deployment_track_gates_on_mb1_research_track_does_not(tmp_path, monkeypatch):
    from kinvox_ml.p6 import champion6 as ch

    monkeypatch.setattr(ch, "DIR", tmp_path)
    big = _chal("wavlm-groupdro", 0.30, mobile=False)      # best security, fails MB1
    small = _chal("whisper-matched_proj_dann", 0.59, mobile=True)
    assert ch.propose(big, "research")[0]                   # research ignores resources
    ok, _, reasons = ch.propose(big, "deployment")
    assert not ok and any("not mobile-feasible" in r for r in reasons)
    assert ch.propose(small, "deployment")[0]               # weaker but deployable: its own track's champion
    research = json.loads((tmp_path / "bundle.json").read_text())
    deploy = json.loads((tmp_path / "deployment" / "bundle.json").read_text())
    assert research["name"] == "wavlm-groupdro" and deploy["name"] == "whisper-matched_proj_dann"
    # the two tracks keep separate histories; the research history stays at the original path
    assert (tmp_path / "history.json").exists() and (tmp_path / "deployment" / "history.json").exists()
    assert {h["track"] for h in json.loads((tmp_path / "history.json").read_text())} == {"research"}


def test_tracks_apply_the_same_security_rule_and_no_track_bypasses_guards(tmp_path, monkeypatch):
    from kinvox_ml.p6 import champion6 as ch

    monkeypatch.setattr(ch, "DIR", tmp_path)
    for track in ch.TRACKS:
        assert not ch.propose(_chal("guard-worst", 0.10, worst=0.25, mobile=True), track)[0]          # worst-corpus guard
        assert not ch.propose(_chal("research-data", 0.10, mobile=True, safe="false"), track)[0]      # licence guard
        dep = {**_chal("corpus-routed", 0.10, mobile=True), "corpus_dependence": {"eer_before": 0.10, "eer_after": 0.30, "eer_after_random_null": 0.12}}
        assert not ch.propose(dep, track)[0]                                                          # dependence guard
    # identical metric vector, tolerances and margins on both tracks
    assert ch.compare(None, _chal("a", 0.1, mobile=True), "research")[0] == ch.compare(None, _chal("a", 0.1, mobile=True), "deployment")[0]


def test_freeze_covers_both_champion_bundles_and_final_scores_both_tracks():
    from kinvox_ml.p6 import eval_final6, freeze6

    assert "champion_p6/bundle.json" in freeze6.POLICY_FILES
    assert "champion_p6/deployment/bundle.json" in freeze6.POLICY_FILES     # a swapped deployment champion changes the fingerprint
    assert set(eval_final6.BUNDLES) == {"research", "deployment"}
    import re

    src = (Path(__file__).resolve().parents[1] / "kinvox_ml" / "p6" / "eval_final6.py").read_text()
    calls = re.findall(r"^\s*\w+\s*=\s*start_final\(\)", src, re.M)
    assert len(calls) == 1, "both tracks must be scored inside ONE one-shot final run"


def test_mb1_helper_reads_measurements_and_never_relaxes_the_bar(tmp_path, monkeypatch):
    from kinvox_ml.p6 import mobile

    monkeypatch.setattr(mobile, "DOCS", tmp_path)
    (tmp_path / "mobile.json").write_text(json.dumps({
        "whisper_base": {"int8_mb": 40.0, "latency_2s_int8_1thread": 0.2},
        "wavlm": {"int8_mb_estimate": 317.0, "latency_2s_torch_fp32_1thread": 2.0}}))
    assert mobile.mb1("whisper")["mobile_feasible"] is True
    w = mobile.mb1("wavlm")
    assert w["mobile_feasible"] is False and "317" in w["reason"] and "1 thread" in w["reason"]
    assert (mobile.MB1_INT8_MB, mobile.MB1_LATENCY_1THREAD_S) == (150.0, 0.5)   # frozen bar values
    monkeypatch.setattr(mobile, "DOCS", tmp_path / "missing")
    assert mobile.mb1("whisper")["mobile_feasible"] is False                    # no evidence => not eligible


# --------------------------------------------------------------------------- streaming: spike cannot escalate additively


def test_one_extreme_window_cannot_escalate_even_from_an_elevated_accumulator():
    """Regression for a measured spec violation: with escalation keyed on the accumulator alone, a
    single clipped spike plus ordinary following windows drove 6/93 genuine calls to HIGH_RISK."""
    from kinvox_ml.p6.streaming import StreamParams, run

    p = StreamParams(drift=0.5, a_watch=1.5, a_susp=3.0, a_high=6.0)
    # a call already accumulating mild evidence, then ONE huge window, then ordinary windows
    llr = [0.6] * 8 + [p.llr_clip * 10] + [0.4] * 12
    st = run(llr, p).states
    assert "HIGH_RISK" not in st, "a single window must never reach HIGH_RISK"
    assert "SUSPICIOUS" not in st, "a single window must never reach SUSPICIOUS"
    # sustained genuine-looking spoof evidence still escalates
    sustained = run([2.5] * 12, p).states
    assert sustained[-1] == "HIGH_RISK"


def test_support_run_resets_on_a_single_non_supporting_window():
    from kinvox_ml.p6.streaming import StreamParams, run

    p = StreamParams(drift=0.5, a_watch=1.5, a_susp=3.0, a_high=6.0, persist=2, min_high_windows=3)
    # alternating supporting / non-supporting windows keep the accumulator high but never sustain
    alt = run([4.0, -0.1] * 12, p).states
    assert "HIGH_RISK" not in alt
