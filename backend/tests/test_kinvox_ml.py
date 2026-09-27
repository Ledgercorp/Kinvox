"""Kinvox-CM (Phase 5) guards: partitions, leakage, provenance, augmentation, models, training,
checkpoint integrity, fusion with missing signals, lineage and the final-set guard."""

import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from kinvox_ml import augment, partition, registry
from kinvox_ml.audio import SR, windows
from kinvox_ml.partition import LeakageError, check_no_leakage, clip_split

MANIFEST = Path(__file__).resolve().parents[1] / "p5_data" / "manifest_v1.jsonl"


def harmonic(seconds=3.0, f0=140.0, seed=0):
    t = np.arange(int(seconds * SR)) / SR
    x = sum((1 / k) * np.sin(2 * np.pi * f0 * k * t) for k in range(1, 25)) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t))
    return (0.3 * x / np.max(np.abs(x)) + 0.002 * np.random.default_rng(seed).standard_normal(len(t))).astype(np.float32)


# --------------------------------------------------------------------------- generators and partitions


def test_generator_holdout_holds_and_is_enforced(monkeypatch):
    registry.check_generator_holdout()
    assert registry.families(registry.FINAL) & (registry.families(registry.TRAIN) | registry.families(registry.CALIB)) == set()
    bad = dict(registry.GENERATORS)
    bad["x"] = dataclasses.replace(bad["piper"], name="x", split=registry.FINAL)  # a VITS model in FINAL
    monkeypatch.setattr(registry, "GENERATORS", bad)
    with pytest.raises(ValueError, match="final architecture"):
        registry.check_generator_holdout()


def test_final_generators_refused_before_freeze():
    from kinvox_ml.attacks.build_dev_corpus import Writer

    for g in ("zipvoice", "pocket", "matcha", "supertonic"):
        with pytest.raises(PermissionError):
            Writer(g)


def test_speaker_partition_is_deterministic_and_matches_committed_file():
    committed = json.loads(partition.SPEAKER_FILE.read_text())
    rebuilt = partition.build_speaker_partition(committed["vctk56_ids"], committed["librispeech_ids"])
    assert rebuilt == committed["speakers"]
    finals = [k for k, v in rebuilt.items() if v == "final"]
    assert len(finals) == 30 and all(k.startswith("vctk56:") for k in finals)
    assert not any(v == "final" for k, v in rebuilt.items() if k.startswith("librispeech:"))
    # order of input does not matter
    assert partition.build_speaker_partition(committed["vctk56_ids"][::-1], committed["librispeech_ids"][::-1]) == rebuilt


def test_clip_split_rules():
    spk = {"vctk56:p1": "final", "vctk56:p2": "train", "librispeech:ls-1": "calib"}
    assert clip_split("bonafide", None, "vctk56:p1", spk) == "final"
    assert clip_split("bonafide", None, None, spk) is None
    # a TRAIN generator cloning a FINAL speaker: dropped (the final voice must not reach training)
    assert clip_split("spoof", "yourtts", "vctk56:p1", spk) is None
    assert clip_split("spoof", "yourtts", "vctk56:p2", spk) == "train"
    # a CALIB generator cloning a TRAIN speaker: dropped
    assert clip_split("spoof", "knnvc", "vctk56:p2", spk) is None
    assert clip_split("spoof", "knnvc", "librispeech:ls-1", spk) == "calib"
    assert clip_split("spoof", "zipvoice", "vctk56:p1", spk) == "final"
    assert clip_split("spoof", "kokoro", None, spk) == "calib"
    for excluded in ("espeak", "manual", "nonexistent"):
        assert clip_split("spoof", excluded, None, spk) is None


def _rec(i, split, label="spoof", speaker=None, fam="vits"):
    return {"clip_id": str(i), "split": split, "label": label, "speaker": speaker, "architecture_family": fam if label == "spoof" else None}


def test_leakage_guard():
    ok = [_rec(1, "train", speaker="a"), _rec(2, "train", "bonafide", "a"), _rec(3, "calib", fam="styletts2", speaker="b")]
    check_no_leakage(ok, {"train", "calib"})
    with pytest.raises(LeakageError, match="allowed"):
        check_no_leakage(ok + [_rec(4, "final", fam="flow-matching")], {"train", "calib"})
    with pytest.raises(LeakageError, match="speaker|appears"):
        check_no_leakage(ok + [_rec(5, "calib", "bonafide", "a")], {"train", "calib"})
    with pytest.raises(LeakageError, match="vits"):
        check_no_leakage(ok + [_rec(6, "calib", fam="vits", speaker="c")], {"train", "calib"})


@pytest.mark.skipif(not MANIFEST.exists(), reason="Phase 5 manifest not built on this machine")
def test_built_manifest_has_no_leakage_and_no_final_in_development():
    from kinvox_ml import manifest

    recs = manifest.load(MANIFEST)
    dev = [r for r in recs if r["split"] in ("train", "calib")]
    check_no_leakage(dev, {"train", "calib"})
    final_speakers = {k for k, v in partition.load_speaker_partition().items() if v == "final"}
    assert not any(r.get("speaker") in final_speakers for r in dev)
    assert not any(r.get("architecture_family") in registry.families(registry.FINAL) for r in dev)
    assert manifest.manifest_hash(MANIFEST) == MANIFEST.with_suffix(".sha256").read_text().strip()
    for r in recs:  # provenance fields on every record
        assert r["license"] and r["clip_id"] and r["split"] in registry.SPLITS


# --------------------------------------------------------------------------- artifacts


def test_artifact_hash_verification(tmp_path, monkeypatch):
    name = "prematch_g_02500000.pt"
    monkeypatch.setattr(registry, "MODELS", tmp_path)
    with pytest.raises(FileNotFoundError):
        registry.verify_artifact(name)
    (tmp_path / name).write_bytes(b"not the vocoder")
    with pytest.raises(ValueError, match="hash mismatch"):
        registry.verify_artifact(name)
    with pytest.raises(KeyError):
        registry.verify_artifact("unknown.pt")


def test_artifacts_registry_is_complete():
    for name, a in registry.ARTIFACTS.items():
        assert len(a["sha256"]) == 64 and a["size_bytes"] > 0 and a["url"]


# --------------------------------------------------------------------------- audio and augmentation


def test_windows_never_tile_or_pad():
    x = harmonic(9.0)
    ws = windows(x)
    assert [len(w) for w in ws] == [64000, 64000]  # 1 s remainder (< 2 s) dropped
    assert windows(harmonic(1.5)) == []
    assert len(windows(harmonic(3.0))[0]) == 48000


@pytest.mark.parametrize("op", augment.OPS)
def test_augmentation_ops_are_reproducible(op):
    x = harmonic(2.0)
    a, b = augment.apply_named(x, op, "key"), augment.apply_named(x, op, "key")
    assert np.array_equal(a, b) and len(a) == len(x) and np.isfinite(a).all()


def test_augmentation_chains_are_reproducible_and_ordered():
    for k in range(20):
        c1, c2 = augment.sample_chain(f"c{k}"), augment.sample_chain(f"c{k}")
        assert c1 == c2 and 1 <= len(c1.ops) <= 3
        assert sum(o in augment.CODEC_OPS for o in c1.ops) <= 1


# --------------------------------------------------------------------------- models, training, checkpoints


def test_models_forward_and_lineage():
    from kinvox_ml.models.cm import ARCHS

    from app.authn.antispoof import Lineage

    x, L = torch.randn(2, 32000) * 0.1, torch.tensor([32000, 20000])
    assert ARCHS["lcnn"]()(x, L).shape == (2,)
    assert ARCHS["rawresnet"]()(x, L).shape == (2,)
    assert ARCHS["sslhead"]()(torch.randn(3, 13, 2048)).shape == (3,)
    aasist = Lineage("aasist", "raw-waveform-sinc", "asvspoof2019-la")
    fams = [ARCHS[a].family for a in ("lcnn", "rawresnet", "sslhead")]
    for f in fams:
        assert Lineage(f["model_family"], f["representation_family"], f["training_dataset_family"]).independent_of(aasist)
    assert len({f["representation_family"] for f in fams}) == 3


@pytest.fixture
def tiny_bank(tmp_path, monkeypatch):
    from kinvox_ml import data

    monkeypatch.setattr(data, "CACHE", tmp_path)
    recs = []
    for i in range(24):
        spoof = i % 2 == 1
        f = tmp_path / f"c{i}.wav"
        x = harmonic(4.5, f0=120 + 7 * i, seed=i)
        if spoof:  # a crude "vocoder" artefact: a steady 6 kHz tone
            x = x + 0.02 * np.sin(2 * np.pi * 6000 * np.arange(len(x)) / SR).astype(np.float32)
        import soundfile as sf

        sf.write(f, x, SR)
        recs.append({"path": str(f), "clip_id": f"c{i}", "label": "spoof" if spoof else "bonafide", "split": "train",
                     "speaker": f"s{i // 2}", "generator": "piper" if spoof else None, "architecture_family": "vits" if spoof else None})
    data.build_bank("tiny", recs, variants=2, max_windows=1, progress_every=0)
    return tmp_path


def test_training_smoke_run_writes_complete_experiment_and_checkpoint(tiny_bank, monkeypatch):
    from kinvox_ml import data
    from kinvox_ml.runtime import CheckpointError, load_run
    from kinvox_ml.training import run as runmod

    monkeypatch.setattr(runmod, "RUNS", tiny_bank / "runs")
    monkeypatch.setattr(runmod, "manifest_hash", lambda *a, **k: "test")
    # every sub-split must be non-empty for the smoke run: put half the speakers in train-val
    monkeypatch.setattr(data, "sub_split", lambda r: "train-val" if int(r["speaker"][1:]) % 2 else "train-fit")
    data.build_bank("tiny", [json.loads(l) | {"path": str(tiny_bank / f"{json.loads(l)['clip_id']}.wav")}
                             for l in []] or _tiny_records(tiny_bank), variants=2, max_windows=1, progress_every=0)
    out = runmod.run({"architecture": "lcnn", "train_bank": "tiny", "max_epochs": 2, "batch_size": 8, "patience": 5,
                      "crop_seconds": 2.0, "experiment_id": "smoke", "seed": 3})
    exp = json.loads((out / "experiment.json").read_text())
    for field in runmod.EXPERIMENT_FIELDS:
        assert field in exp, field
    model, exp2 = load_run(out)
    assert exp2["checkpoint_hash"] == exp["checkpoint_hash"]
    # determinism: same seed -> same initial state
    assert exp["initialization"]["state_sha256"] == runmod._state_hash(torch.manual_seed(3) and __import__("kinvox_ml.models.cm", fromlist=["ARCHS"]).ARCHS["lcnn"]())
    # corrupted checkpoint -> refused
    ck = out / "checkpoint.pt"
    raw = ck.read_bytes()
    ck.write_bytes(raw[:-100])
    with pytest.raises(CheckpointError, match="hash mismatch"):
        load_run(out)
    # hash updated but file truncated -> unreadable, still refused
    e = json.loads((out / "experiment.json").read_text())
    import hashlib

    e["checkpoint_hash"] = hashlib.sha256(ck.read_bytes()).hexdigest()
    (out / "experiment.json").write_text(json.dumps(e))
    with pytest.raises(CheckpointError, match="unreadable"):
        load_run(out)
    ck.unlink()
    with pytest.raises(CheckpointError, match="missing"):
        load_run(out)


def _tiny_records(root):
    recs = []
    for i in range(24):
        spoof = i % 2 == 1
        recs.append({"path": str(root / f"c{i}.wav"), "clip_id": f"c{i}", "label": "spoof" if spoof else "bonafide", "split": "train",
                     "speaker": f"s{i // 2}", "generator": "piper" if spoof else None, "architecture_family": "vits" if spoof else None})
    return recs


# --------------------------------------------------------------------------- fusion


def test_fusion_is_monotonic_and_handles_missing_signals():
    from kinvox_ml.fusion.fuse import Fusion, fit

    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    a = y * 2.0 + rng.normal(0, 1, n)          # informative
    b = rng.normal(0, 1, n)                    # useless
    c = -(y * 1.0) + rng.normal(0, 1, n)       # anti-informative: must not get a negative weight
    X = np.stack([a, b, c], 1)
    X[rng.random(n) < 0.1, 1] = np.nan
    f = fit(["a", "b", "c"], X, y)
    assert all(w >= 0 for w in f.weights) and f.weights[0] > 0.5 and f.weights[2] < 1e-6
    p_full = f.prob_spoof({"a": 3.0, "b": 0.0, "c": 0.0})
    p_missing = f.prob_spoof({"a": None, "b": 0.0, "c": 0.0})
    assert 0 < p_missing < 1 and p_full > 0.5
    assert f.missing({"a": None, "b": 1.0}) == ["a", "c"]
    # monotonic in each detector
    assert f.prob_spoof({"a": 2.0, "b": 0, "c": 0}) >= f.prob_spoof({"a": 1.0, "b": 0, "c": 0})
    assert Fusion.from_json(f.to_json()).logit({"a": 1.0}) == pytest.approx(f.logit({"a": 1.0}))


def test_speaker_compromise_counts_speakers_not_clips():
    from kinvox_ml.evaluation.metrics import speaker_compromise

    acc = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 1])
    spk = ["a"] * 5 + ["b"] * 5
    r = speaker_compromise(acc, spk, n_boot=200)
    assert r["speakers_attacked"] == 2 and r["speakers_defeated_at_least_once"] == 2 and r["fraction_defeated"] == 1.0
    assert r["clip_acceptance"]["rate"] == pytest.approx(0.2)


# --------------------------------------------------------------------------- policy, champion, final guard


def _toy_fusion():
    from kinvox_ml.fusion.fuse import Fusion

    return Fusion(["a", "b"], [0.0, 0.0], [1.0, 1.0], [1.0, 1.0], [0.5, 0.5], -1.0)


def test_policy_never_accepts_with_a_missing_detector_or_low_speaker_score():
    from kinvox_ml.policy import VoicePolicy

    p = VoicePolicy(_toy_fusion(), tau_cm=0.0, tau_spk=0.5, required=["a", "b"])
    assert p.decide({"a": -3.0, "b": -3.0}, 0.9).accept
    d = p.decide({"a": -3.0, "b": None}, 0.9)
    assert not d.accept and "detector_unavailable:b" in d.reasons
    assert not p.decide({"a": -3.0, "b": -3.0}, 0.2).accept
    assert not p.decide({"a": -3.0, "b": -3.0}, None).accept
    assert not p.decide({"a": 3.0, "b": 3.0}, 0.9).accept
    assert not p.decide({"a": -3.0, "b": -3.0}, 0.9, quality_ok=False).accept


def test_champion_promotion_rules(tmp_path, monkeypatch):
    from kinvox_ml import champion as ch

    monkeypatch.setattr(ch, "DIR", tmp_path)
    monkeypatch.setattr(ch, "BUNDLES", tmp_path / "bundles")
    monkeypatch.setattr(ch, "CURRENT", tmp_path / "bundle.json")
    monkeypatch.setattr(ch, "HISTORY", tmp_path / "history.json")

    def b(knn, worst, clean=0.9, tel=0.8, imp=0.002, tag=0):
        return {"detectors": {"x": {"checkpoint_hash": str(tag)}}, "fusion": {"t": tag}, "thresholds": {}, "speaker_model": "titanet",
                "dev_metrics": {"knnvc_clone_acceptance": knn, "worst_family_acceptance": worst, "impostor_acceptance": imp,
                                "genuine_acceptance": {"clean": clean, "telephone": tel}}}

    assert not ch.propose(b(0.30, 0.40, imp=0.02, tag=0))[0]        # a first champion must pass the guards too
    assert ch.propose(b(0.30, 0.40, tag=1))[0]                      # first champion
    assert not ch.propose(b(0.295, 0.40, tag=2))[0]                 # not enough better
    assert ch.propose(b(0.20, 0.35, tag=3))[0]                      # better
    assert not ch.propose(b(0.10, 0.20, clean=0.80, tag=4))[0]      # clean guard
    assert not ch.propose(b(0.10, 0.20, imp=0.02, tag=5))[0]        # impostor guard
    hist = json.loads((tmp_path / "history.json").read_text())
    assert [h["promoted"] for h in hist] == [False, True, False, True, False, False]
    assert len(list((tmp_path / "bundles").glob("*.json"))) == 6    # nothing overwritten
    ch.void_current("test")
    assert not (tmp_path / "bundle.json").exists() and len(list((tmp_path / "bundles").glob("*.json"))) == 6
    assert json.loads((tmp_path / "history.json").read_text())[-1]["reason"] == "test"


def test_final_corpus_builder_refuses_before_freeze(tmp_path, monkeypatch):
    from kinvox_ml.attacks import build_final_corpus as bf

    monkeypatch.setattr(bf, "FROZEN", tmp_path / "FROZEN.json")
    with pytest.raises(PermissionError, match="freeze"):
        bf.check_frozen()
    (tmp_path / "FROZEN.json").write_text(json.dumps({"policy_sha256": "0" * 64}))
    with pytest.raises(PermissionError, match="policy changed"):
        bf.check_frozen()


# --------------------------------------------------------------------------- final evaluation


def test_final_records_refused_before_freeze(tmp_path, monkeypatch):
    from kinvox_ml.attacks import build_final_corpus as bf
    from kinvox_ml.evaluation import final_eval

    monkeypatch.setattr(bf, "FROZEN", tmp_path / "FROZEN.json")
    with pytest.raises(PermissionError, match="freeze"):
        final_eval.final_records()


def _fake_final_bank(root: Path, n_spk: int = 4):
    """A bank in the layout build_bank writes, with precomputed CM scores and embeddings:
    genuine clips score low, clones of speaker s0 by 'pocket' slip under tau_cm."""
    rng = np.random.default_rng(0)
    d = root / "bank_final"
    d.mkdir(parents=True)
    idx, E = [], []
    speakers = [f"vctk56:p{900 + i}" for i in range(n_spk)]
    enr = {s: rng.normal(size=8) for s in speakers}
    cm = []

    def add(clip, label, spk, gen, kind, cond, score, emb):
        idx.append({"clip_id": clip, "path": f"/x/{clip}.wav", "window": 0, "variant": 0, "ops": [cond], "length": 32000, "condition": cond,
                    "label": label, "split": "final", "sub_split": "final", "speaker": spk, "voice": spk, "generator": gen,
                    "architecture_family": registry.GENERATORS[gen].architecture_family if gen else None, "vocoder_family": None,
                    "kind": kind, "source": "t"})
        cm.append(score)
        E.append(emb)

    for s in speakers:
        for u in range(3):
            for c in ("clean", "telephone", "opus12", "noise20"):
                add(f"{s}-g{u}", "bonafide", s, None, "bonafide", c, -3.0, enr[s] + 0.1 * rng.normal(size=8))
        for gen, kind in (("pocket", "clone"), ("zipvoice", "clone_challenge"), ("yourtts", "clone")):
            for c in ("clean", "telephone"):
                slip = gen == "pocket" and s == speakers[0]
                add(f"{s}-{gen}", "spoof", s, gen, kind, c, -3.0 if slip else 3.0, enr[s] + 0.2 * rng.normal(size=8))
    for c in ("clean",):
        add("matcha-0", "spoof", None, "matcha", "synthetic", c, 3.0, rng.normal(size=8))
    np.save(d / "audio.npy", np.zeros((len(idx), 10), np.float16))
    np.save(d / "lengths.npy", np.full(len(idx), 10, np.int32))
    (d / "index.jsonl").write_text("\n".join(json.dumps(r) for r in idx) + "\n")
    (d / "bank.json").write_text(json.dumps({"name": "final", "index_sha256": "t"}))
    np.save(d / "cm_exp1.npy", np.array(cm, np.float32))
    np.save(d / "titanet.npy", np.array(E, np.float32))
    (d / "enroll_titanet.json").write_text(json.dumps({s: {"vector": v.tolist()} for s, v in enr.items()}))
    return speakers


def test_final_eval_rows_policy_and_insufficient_data(tmp_path, monkeypatch):
    from kinvox_ml import data
    from kinvox_ml.data import Bank
    from kinvox_ml.evaluation import final_eval

    monkeypatch.setattr(data, "CACHE", tmp_path)
    speakers = _fake_final_bank(tmp_path)
    monkeypatch.setattr(final_eval, "k14", lambda: {"row": "K14", "status": "MET"})
    bundle = {"detectors": {"cm": {"kind": "kinvox-cm", "experiment_id": "exp1", "checkpoint_hash": "h",
                                   "model_family": {"representation_family": "ssl"}}},
              "fusion": {"names": ["cm"], "mean": [0.0], "std": [1.0], "weights": [1.0], "missing_offsets": [0.0], "bias": 0.0},
              "thresholds": {"tau_cm": 0.0, "tau_spk": 0.5}, "speaker_model": "titanet"}
    res = final_eval.evaluate(bundle, Bank("final"), dev_report=None)
    rows = {r["row"]: r for r in res["rows"]}
    assert set(rows) == {f"K{i}" for i in range(1, 15)}
    # tiny data: every data-bound row is INSUFFICIENT DATA, never MET
    for k in ("K1", "K5", "K6", "K7", "K9", "K12"):
        assert rows[k]["status"] == "INSUFFICIENT DATA", k
    assert rows["K13"]["status"] == "INSUFFICIENT DATA"
    # genuine all accepted; the slipping pocket clones of one speaker are counted per speaker
    assert rows["K1"]["result"]["rate"] == 1.0
    k9 = rows["K9"]["result"]
    assert k9["speakers_attacked"] == len(speakers) and k9["speakers_defeated_at_least_once"] == 1
    assert rows["K6"]["result"]["k"] == 0  # yourtts clones all flagged
    assert rows["K12"]["result"]["n"] == len(speakers)  # one synthetic clip vs every voiceprint
    assert res["breakdown"]["cm_only_spoof_acceptance"]["pocket"]["k"] == 2


# --------------------------------------------------------------------------- replay collection kit


def test_replay_kit_refuses_copies_unlabelled_rows_and_changed_sources(tmp_path):
    import soundfile as sf

    from kinvox_ml import replay_kit as rk

    kit, recs, root = tmp_path / "kit", tmp_path / "rec", tmp_path / "root"
    (kit / "playlist").mkdir(parents=True)
    recs.mkdir()
    src = kit / "playlist" / "000.wav"
    x = harmonic(2.0, f0=150, seed=1)
    sf.write(src, x, SR)
    good = recs / "a.wav"
    sf.write(good, (0.5 * x + 0.01 * np.random.default_rng(0).normal(size=len(x))).astype(np.float32), SR)
    import shutil

    shutil.copyfile(src, recs / "copy.wav")
    base = {"playlist_file": "000.wav", "source_kind": "genuine", "speaker": "librispeech:1", "source_sha256": rk._sha(src),
            "chain_id": "A", "playback_device": "phone", "room": "kitchen", "capture_device": "phone2", "distance_cm": "50", "notes": ""}
    rows = [{**base, "row": 0, "recording_file": "a.wav"}, {**base, "row": 1, "recording_file": "copy.wav"},
            {**base, "row": 2, "recording_file": "a.wav", "room": ""}]
    import csv

    with open(kit / "sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rk.SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)
    res = rk.ingest(kit, recs, root)
    assert res["ingested"] == 1
    assert any("byte copy" in e for e in res["errors"]) and any("room not filled" in e for e in res["errors"])
    man = json.loads((root / "MANIFEST.json").read_text())
    (entry,) = man["files"].values()
    assert entry["category"] == "E" and entry["replay"]["chain_id"] == "A"
    sf.write(src, x * 0.3, SR)  # source changed after the sheet was written
    with pytest.raises(rk.IngestError, match="playlist file changed"):
        rk.check_row(rows[0], kit, recs)


def test_hard_negative_run_mines_train_fit_only_and_records_provenance(tiny_bank, monkeypatch):
    from kinvox_ml import data
    from kinvox_ml.training import run as runmod

    monkeypatch.setattr(runmod, "RUNS", tiny_bank / "runs")
    monkeypatch.setattr(runmod, "manifest_hash", lambda *a, **k: "test")
    monkeypatch.setattr(data, "sub_split", lambda r: "train-val" if int(r["speaker"][1:]) % 2 else "train-fit")
    data.build_bank("tiny", _tiny_records(tiny_bank), variants=2, max_windows=1, progress_every=0)
    base = {"architecture": "lcnn", "train_bank": "tiny", "max_epochs": 1, "batch_size": 8, "patience": 5, "crop_seconds": 2.0, "seed": 3}
    first = runmod.run({**base, "experiment_id": "hn0"})
    second = runmod.run({**base, "experiment_id": "hn1", "hard_negative": {"from_run": str(first), "top_fraction": 0.25, "mix": 0.5}})
    exp0 = json.loads((first / "experiment.json").read_text())
    exp = json.loads((second / "experiment.json").read_text())
    assert exp["hard_negative"]["from_checkpoint_hash"] == exp0["checkpoint_hash"]
    b = data.Bank("tiny")
    fit = set(b.select(sub_split="train-fit").tolist())
    assert exp["hard_negative"]["pool"] == max(1, int(len(fit) * 0.25))


def test_monotonic_sasv_respects_signs_even_when_data_disagree():
    from kinvox_ml.sasv.prototype import fit_monotonic_lr

    rng = np.random.default_rng(0)
    n = 400
    y = rng.integers(0, 2, n)
    spk = y + 0.3 * rng.normal(size=n)
    cm = -y + 0.3 * rng.normal(size=n)
    bad = y + 0.3 * rng.normal(size=n)  # a CM whose spoof logit correlates with *acceptance*
    m = fit_monotonic_lr(np.column_stack([spk, cm, bad]), y, signs=[1, -1, -1])
    c = m.coef_[0]
    assert c[0] > 0 and c[1] < 0 and c[2] <= 1e-12
    acc = (m.decision_function(np.column_stack([spk, cm, bad])) > 0) == (y == 1)
    assert acc.mean() > 0.9


def test_baseline_shards_cover_every_window_exactly_once():
    from kinvox_ml.evaluation.score_baselines import shard_range

    for n in (0, 1, 7, 10773):
        for k in (1, 2, 3, 4):
            spans = [shard_range(n, i, k) for i in range(k)]
            assert spans[0][0] == 0 and spans[-1][1] == n
            assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


def test_app_adapter_loads_bundle_and_fails_closed(tiny_bank, monkeypatch, tmp_path):
    from kinvox_ml import data, registry
    from kinvox_ml.training import run as runmod

    from app.authn.kinvox_cm import load_kinvox_cm

    monkeypatch.setattr(runmod, "RUNS", tiny_bank / "runs")
    monkeypatch.setattr(runmod, "manifest_hash", lambda *a, **k: "test")
    monkeypatch.setattr(data, "sub_split", lambda r: "train-val" if int(r["speaker"][1:]) % 2 else "train-fit")
    data.build_bank("tiny", _tiny_records(tiny_bank), variants=2, max_windows=1, progress_every=0)
    out = runmod.run({"architecture": "lcnn", "train_bank": "tiny", "max_epochs": 1, "batch_size": 8, "patience": 5,
                      "crop_seconds": 2.0, "experiment_id": "adapter", "seed": 3})
    exp = json.loads((out / "experiment.json").read_text())
    monkeypatch.setattr(registry, "BACKEND", tiny_bank)
    bundle = {"bundle_id": "t", "detectors": {"lcnn": {"kind": "kinvox-cm", "run": str(out.relative_to(tiny_bank)),
                                                       "checkpoint_hash": exp["checkpoint_hash"],
                                                       "model_family": {"representation_family": "spectral-lfcc"}}},
              "fusion": {"names": ["lcnn"], "mean": [0.0], "std": [1.0], "weights": [1.0], "missing_offsets": [0.0], "bias": 0.0},
              "thresholds": {"tau_cm": 0.0, "tau_spk": 0.5}, "speaker_model": "titanet"}
    bp = tmp_path / "bundle.json"
    bp.write_text(json.dumps(bundle))
    d = load_kinvox_cm(bp)
    assert d.available and d.lineage.training_dataset_family == "kinvox-p5"
    r = d.score(harmonic(3.0))
    assert r.available and 0.0 <= r.probability <= 1.0 and "tau_cm" in r.detail
    assert load_kinvox_cm(tmp_path / "missing.json").available is False
    ck = out / "checkpoint.pt"
    ck.write_bytes(ck.read_bytes()[:-10])  # altered checkpoint -> refused, never "clear"
    bad = load_kinvox_cm(bp)
    assert bad.available is False and "hash mismatch" in bad.score(harmonic(3.0)).detail
