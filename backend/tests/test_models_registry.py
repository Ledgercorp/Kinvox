"""Model artifacts are pinned, hash-verified, and loaders fail closed."""

import shutil
from pathlib import Path

import pytest

from app.authn.antispoof import UnavailableDetector, load_detector
from app.authn.registry import REGISTRY, artifact

WEIGHTS = Path(__file__).resolve().parents[1] / "models" / "AASIST.pth"


def test_registry_entries_are_pinned():
    for a in REGISTRY.values():
        assert len(a.sha256) == 64
        assert a.version not in ("", "latest", "main", "master")
        assert a.license
        if a.name != "resemblyzer":
            assert a.version in a.url


def test_missing_weights_fail_closed(tmp_path):
    det = load_detector("aasist", str(tmp_path / "nope.pth"), threads=1)
    assert isinstance(det, UnavailableDetector) and "missing" in det.reason
    with pytest.raises(FileNotFoundError):
        artifact("aasist").verify(tmp_path / "nope.pth")


def test_tampered_weights_fail_closed(tmp_path):
    if not WEIGHTS.exists():
        pytest.skip("AASIST weights not downloaded")
    bad = tmp_path / "AASIST.pth"
    shutil.copy(WEIGHTS, bad)
    with bad.open("r+b") as f:
        f.seek(100)
        f.write(b"\x00\x01\x02\x03")
    with pytest.raises(ValueError, match="checksum mismatch"):
        artifact("aasist").verify(bad)
    det = load_detector("aasist", str(bad), threads=1)
    assert isinstance(det, UnavailableDetector) and "checksum" in det.reason


def test_resemblyzer_weights_match_registry():
    pytest.importorskip("resemblyzer")
    assert artifact("resemblyzer").verify()  # raises on mismatch
