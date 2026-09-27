"""Voice embeddings are biometric data: encrypted at rest, bound to their row, rotatable."""

import base64

import numpy as np
import pytest

from app.crypto import Keyring, new_key_env_entry, set_keyring
from app.db import SessionLocal
from app.models import Voiceprint
from app.voiceprints import load, store

from .conftest import signup, voice_like, wav_bytes


def keyring(*entries):
    return Keyring.from_env(",".join(entries))


@pytest.fixture
def keys():
    k1, k2 = new_key_env_entry("k1"), new_key_env_entry("k2")
    yield k1, k2
    set_keyring(None)


def test_roundtrip_and_row_binding(keys):
    k1, _ = keys
    set_keyring(keyring(k1))
    import uuid

    vp = Voiceprint(user_id=uuid.uuid4())
    wide, narrow = np.random.default_rng(0).standard_normal(256).astype(np.float32), None
    store(vp, wide, narrow)
    assert vp.embedding.startswith(b"KVX1") and vp.embedding_key_id == "k1"
    assert not np.frombuffer(vp.embedding[16:16 + 1024], dtype=np.float32).tolist() == wide.tolist()  # not plaintext
    got, _ = load(vp)
    assert np.allclose(got, wide)
    # Ciphertext copied into another user's row does not decrypt (AAD binds user id + column).
    other = Voiceprint(user_id=uuid.uuid4(), embedding=vp.embedding, embedding_key_id="k1")
    with pytest.raises(Exception):
        load(other)


def test_key_rotation_and_missing_key(keys):
    k1, k2 = keys
    import uuid

    set_keyring(keyring(k1))
    vp = Voiceprint(user_id=uuid.uuid4())
    wide = np.ones(256, dtype=np.float32)
    store(vp, wide, wide)
    # New current key, old key still present: reads work, re-store re-encrypts under k2.
    set_keyring(keyring(k2, k1))
    w, n = load(vp)
    store(vp, w, n)
    assert vp.embedding_key_id == "k2"
    # Old key dropped: rows under k1 are unreadable (fail closed), rows under k2 fine.
    set_keyring(keyring(k2))
    assert np.allclose(load(vp)[0], wide)
    legacy = Voiceprint(user_id=vp.user_id, embedding=b"KVX1" + b"x" * 40, embedding_key_id="k1")
    with pytest.raises(KeyError):
        load(legacy)


def test_plaintext_row_is_not_used_once_encryption_is_on(keys):
    k1, _ = keys
    import uuid

    set_keyring(Keyring.from_env(None))
    vp = Voiceprint(user_id=uuid.uuid4())
    store(vp, np.ones(256, dtype=np.float32), None)
    assert vp.embedding_key_id is None and not vp.embedding.startswith(b"KVX1")
    assert np.allclose(load(vp)[0], 1.0)  # dev without a key: plaintext by design
    set_keyring(keyring(k1))
    with pytest.raises(ValueError, match="unencrypted"):
        load(vp)  # fail closed until startup encrypts it (tests/test_legacy_voiceprints.py)


def test_bad_env_rejected():
    with pytest.raises(ValueError):
        Keyring.from_env("k1:" + base64.b64encode(b"short").decode())


def test_api_stores_ciphertext_and_verifies_through_it(client, keys):
    k1, _ = keys
    set_keyring(keyring(k1))
    from .test_api import enroll, family_with_two, verify

    mom_h, mom, kid_h, kid = family_with_two(client)
    assert enroll(client, kid_h).status_code == 201
    with SessionLocal() as db:
        row = db.query(Voiceprint).one()
        assert row.embedding_key_id == "k1" and row.embedding.startswith(b"KVX1")
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    assert r["details"]["speaker_similarity"] > 0.9
    # Key gone: verification fails closed instead of comparing garbage.
    set_keyring(Keyring.from_env(None))
    assert verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).status_code == 503


def test_evidence_never_contains_embeddings(client):
    from .test_api import enroll, family_with_two, verify

    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    import json

    blob = json.dumps(r)
    # A 256-float vector would show up as a long run of numbers; nothing in the response is that long.
    assert max((len(x) for x in blob.split("[")), default=0) < 2000
    with SessionLocal() as db:
        from app.models import AuditEvent, VerificationLog

        for log in db.query(VerificationLog).all():
            assert "embedding" not in json.dumps(log.evidence)
        for e in db.query(AuditEvent).all():
            assert "embedding" not in json.dumps(e.detail or {})
