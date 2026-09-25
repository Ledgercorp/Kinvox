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
    assert {g.architecture_family for g in final} == {"neural-hmm", "conformer-cfm"}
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
            self.index.append({"label": "spoof" if spoof else "bonafide", "corpus": None if spoof else corpus, "target_corpus": corpus if spoof else None,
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
