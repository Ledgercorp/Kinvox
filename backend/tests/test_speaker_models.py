"""Challenger speaker embedders behind the Embedder protocol: real-model checks run only when
the pinned artifacts and evaluation audio are present locally (never in CI); the fail-closed
paths (missing artifact, hash mismatch, unknown name) always run."""

import shutil
from pathlib import Path

import numpy as np
import pytest

from app.authn import registry
from app.authn.channel import SR

EVAL = Path(__file__).resolve().parents[1] / "eval_data" / "speakers"


def _have(name: str) -> bool:
    try:
        return registry.artifact(name).path.exists()
    except KeyError:
        return False


def _load(path: Path) -> np.ndarray:
    import soundfile as sf

    from app.authn.channel import resample

    wav, sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    return resample(wav, sr, SR)


@pytest.mark.skipif(not (_have("titanet-large") and EVAL.exists()), reason="needs pinned TitaNet weights and local evaluation audio")
def test_titanet_enrol_genuine_and_impostor():
    from app.voice import SherpaSpeakerEmbedder

    e = SherpaSpeakerEmbedder("titanet-large", threads=2)
    assert e.name.startswith("titanet-large@") and len(e.hash) == 64
    spk = [d for d in sorted(EVAL.iterdir()) if (d / "enroll").exists()][:3]
    vps = {d.name: e.embed(_load(sorted((d / "enroll").glob("*"))[0]), SR).vector for d in spk}
    cos = lambda a, b: float(np.dot(a, b))  # vectors are unit-normalised
    for d in spk:
        trial = e.embed(_load(sorted((d / "bonafide").glob("*"))[0])[: 8 * SR], SR).vector
        own = cos(trial, vps[d.name])
        others = [cos(trial, vps[o]) for o in vps if o != d.name]
        assert own > 0.5 and all(own > x + 0.2 for x in others), (d.name, own, others)
    # too little speech -> zero vector, not an exception
    assert not e.embed(np.zeros(SR // 4, dtype=np.float32), SR).vector.any()


def test_unknown_embedder_name_fails_closed(monkeypatch):
    from app import voice

    monkeypatch.setattr(voice, "_embedder", None)
    monkeypatch.setenv("KINVOX_EMBEDDER", "no-such-model")
    from app.config import get_settings

    get_settings.cache_clear()
    try:
        with pytest.raises(KeyError):
            voice.get_embedder()
    finally:
        get_settings.cache_clear()
        monkeypatch.setattr(voice, "_embedder", None)


@pytest.mark.skipif(not _have("titanet-large"), reason="needs the pinned TitaNet weights")
def test_hash_mismatch_refuses_to_load(tmp_path, monkeypatch):
    """A tampered artifact must not load: verify() compares the pinned SHA-256 before use."""
    from app.voice import SherpaSpeakerEmbedder

    a = registry.artifact("titanet-large")
    fake_dir = tmp_path / a.path.parent.name
    fake_dir.mkdir()
    shutil.copy2(a.path, fake_dir / a.path.name)
    with open(fake_dir / a.path.name, "r+b") as f:
        f.seek(1024)
        f.write(b"\x00" * 16)
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    with pytest.raises(Exception, match="(?i)sha|hash|mismatch|verify"):
        SherpaSpeakerEmbedder("titanet-large", threads=1)


def test_missing_artifact_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(registry, "MODELS_DIR", tmp_path)
    with pytest.raises(Exception, match="(?i)missing|not found|no such|exist"):
        registry.artifact("titanet-large").verify()
