"""Phase 1 voiceprints were stored as plaintext float32 bytes. With a key configured they are
encrypted at startup (app.voiceprints.encrypt_legacy_voiceprints), exactly once, all-or-nothing."""

import logging
import uuid
from datetime import datetime, timezone

import numpy as np
import pytest
from fastapi.testclient import TestClient
import sqlalchemy as sa
from sqlalchemy import bindparam, inspect, text

from app.crypto import Keyring, new_key_env_entry, set_keyring
from app.db import SessionLocal, engine
from app.main import app
from app.migrate import upgrade
from app.models import Voiceprint
from app.voiceprints import LegacyVoiceprintError, encrypt_legacy_voiceprints, load

from .conftest import voice_like
from .test_api import enroll, family_with_two, verify

K1 = new_key_env_entry("k1")


@pytest.fixture(autouse=True)
def no_key_after():
    yield
    set_keyring(None)


def sql(stmt, *uuid_params):
    """Raw SQL with UUID parameters bound portably (SQLite stores them as hex strings)."""
    return text(stmt).bindparams(*(bindparam(p, type_=sa.Uuid()) for p in uuid_params))


def raw_rows():
    with engine.connect() as c:
        return {str(uuid.UUID(str(r.id))): (bytes(r.embedding) if r.embedding is not None else None, r.embedding_key_id)
                for r in c.execute(text("SELECT id, embedding, embedding_key_id FROM voiceprints"))}


def test_phase1_database_upgrades_to_head_with_encrypted_voiceprint():
    # Rebuild the Phase 1 database: its create_all schema is revision 0001, with no alembic_version table.
    with engine.begin() as c:
        c.execute(text("DROP TABLE IF EXISTS alembic_version"))
    from app.db import Base

    Base.metadata.drop_all(engine)
    upgrade(engine, "0001")
    with engine.begin() as c:
        c.execute(text("DROP TABLE alembic_version"))
        now = datetime.now(timezone.utc)
        fam, user, vp_id = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        c.execute(sql("INSERT INTO families (id, name, created_at) VALUES (:id, 'Rivera', :now)", "id"), {"id": fam, "now": now})
        c.execute(sql("INSERT INTO users (id, email, display_name, password_hash, family_id, created_at, pin_failed_attempts)"
                      " VALUES (:id, 'sam@example.com', 'Sam', 'x', :fam, :now, 0)", "id", "fam"), {"id": user, "fam": fam, "now": now})
        vec = np.random.default_rng(7).standard_normal(256).astype(np.float32)
        vec /= np.linalg.norm(vec)
        original = vec.tobytes()
        c.execute(sql("INSERT INTO voiceprints (id, user_id, embedding, model, speech_seconds, consent_phrase, consented_at, created_at)"
                      " VALUES (:id, :u, :e, 'resemblyzer-ge2e-256', 12.3, 'phrase', :now, :now)", "id", "u"),
                  {"id": vp_id, "u": user, "e": original, "now": now})

    upgrade(engine)  # the app's startup path: stamps 0001, upgrades to head
    with engine.connect() as c:
        assert c.scalar(text("SELECT version_num FROM alembic_version")) == "0007"
    assert raw_rows()[str(vp_id)] == (original, None)  # schema upgrade alone leaves it plaintext

    set_keyring(Keyring.from_env(K1))
    with SessionLocal() as db:
        assert encrypt_legacy_voiceprints(db) == 1
    stored, key_id = raw_rows()[str(vp_id)]
    assert key_id == "k1" and stored.startswith(b"KVX1") and original not in stored  # encrypted at rest
    with SessionLocal() as db:
        wide, narrow = load(db.get(Voiceprint, vp_id))
    assert wide.tobytes() == original and narrow is None  # exact round trip

    with SessionLocal() as db:
        assert encrypt_legacy_voiceprints(db) == 0  # idempotent
    assert raw_rows()[str(vp_id)] == (stored, "k1")  # ciphertext untouched (a re-encryption would change the nonce)

    with engine.begin() as c:
        c.execute(text("DROP TABLE alembic_version"))
    assert "alembic_version" not in inspect(engine).get_table_names()


def test_startup_encrypts_legacy_row_and_matching_still_works(client):
    mom_h, _, kid_h, kid = family_with_two(client)
    assert enroll(client, kid_h).status_code == 201  # no key: stored plaintext, like Phase 1
    before = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()["details"]["speaker_similarity"]
    (plain, key_id), = raw_rows().values()
    assert key_id is None

    set_keyring(Keyring.from_env(K1))
    assert verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).status_code == 503  # plaintext refused
    with TestClient(app):  # startup runs the backfill
        pass
    (stored, key_id), = raw_rows().values()
    assert key_id == "k1" and stored.startswith(b"KVX1") and plain not in stored
    after = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1))
    assert after.status_code == 200 and after.json()["details"]["speaker_similarity"] == before


def test_malformed_legacy_rows_fail_closed_without_changes(client, caplog):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    enroll(client, mom_h)
    good_id, bad_id = (str(i) for i in (_vp_id(kid["id"]), _vp_id(mom["id"])))
    set_keyring(Keyring.from_env(K1))
    for bad in (b"\x01\x02\x03", np.full(256, np.nan, np.float32).tobytes(), bytes(1024), b"KVX1" + bytes(60)):
        with engine.begin() as c:
            c.execute(sql("UPDATE voiceprints SET embedding = :b WHERE id = :id", "id"), {"b": bad, "id": uuid.UUID(bad_id)})
        before = raw_rows()
        with caplog.at_level(logging.DEBUG), SessionLocal() as db, pytest.raises(LegacyVoiceprintError) as err:
            encrypt_legacy_voiceprints(db)
        assert bad_id in str(err.value) and good_id not in str(err.value)
        assert raw_rows() == before  # all-or-nothing: the valid row was not encrypted either
        assert bad.hex() not in str(err.value) + caplog.text
    with pytest.raises(LegacyVoiceprintError):
        with TestClient(app):  # startup refuses to serve with unencryptable biometric data
            pass


def test_backfill_without_key_fails_closed():
    set_keyring(Keyring.from_env(None))
    with SessionLocal() as db, pytest.raises(RuntimeError, match="KINVOX_EMBEDDING_KEYS"):
        encrypt_legacy_voiceprints(db)


def _vp_id(user_id):
    with SessionLocal() as db:
        return db.query(Voiceprint).filter(Voiceprint.user_id == uuid.UUID(user_id)).one().id
