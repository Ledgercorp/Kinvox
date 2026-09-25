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
