"""Phase 5 is historical evidence: its frozen policy, champion, final result and final corpus
manifest must never change (docs/PHASE5_ARCHIVE.md)."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PINNED = {
    "backend/kinvox_ml/champion/bundle.json": "d15694b2960f183a5fa035717237495bbe2ca0fbccce6b7b05c534f5b363e7e5",
    "backend/kinvox_ml/FROZEN.json": "3880af41e145d64b3d97598ef42e22e2da6647c214e6acfd6cf617315510c502",
    "docs/eval/phase5/final.json": "991ddcf0d5ea434bf682655b6f99bea8d2f4bb13fda642dad63c365b7c081f0f",
    "backend/kinvox_ml/partitions/speakers_v1.json": "a385edacce8061b052359a5428ea483ccff41228edc3696b545201838c6b2f6a",
}


def test_phase5_artifacts_unchanged():
    for rel, want in PINNED.items():
        assert hashlib.sha256((ROOT / rel).read_bytes()).hexdigest() == want, rel


def test_phase5_policy_fingerprint_still_matches_its_freeze():
    from kinvox_ml.freeze import policy_hash

    frozen = json.loads((ROOT / "backend/kinvox_ml/FROZEN.json").read_text())
    assert policy_hash() == frozen["policy_sha256"]


def test_phase5_final_corpus_manifest_is_consistent():
    m = json.loads((ROOT / "docs/eval/phase5/final_corpus_manifest.json").read_text())
    assert m["files"] == len(m["file_sha256"]) == 1200
    assert hashlib.sha256(json.dumps(m["file_sha256"], sort_keys=True).encode()).hexdigest() == m["corpus_sha256"]
