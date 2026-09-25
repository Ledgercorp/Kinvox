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
