"""Alembic migrations must produce exactly the schema the models describe,
and must adopt a database created by the Phase 1 app (metadata.create_all)."""

import tempfile
import uuid
from pathlib import Path

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from sqlalchemy import create_engine, inspect, text

from app.db import Base
from app.migrate import upgrade


def _fresh_engine():
    import os

    url = os.environ["KINVOX_DATABASE_URL"]
    if url.startswith("sqlite"):
        return create_engine(f"sqlite:///{Path(tempfile.mkdtemp()) / 'm.db'}")
    eng = create_engine(url)
    with eng.begin() as c:
        c.execute(text("DROP SCHEMA public CASCADE; CREATE SCHEMA public"))
    return eng


def _diff(eng):
    with eng.connect() as c:
        diffs = compare_metadata(MigrationContext.configure(c, opts={"compare_type": True}), Base.metadata)
    # SQLite reflects JSON as a generic type; ignore type-only noise there.
    if eng.dialect.name == "sqlite":
        diffs = [d for d in diffs if not (isinstance(d, list) and d and d[0][0] == "modify_type")]
    return diffs


@pytest.fixture
def eng():
    e = _fresh_engine()
    yield e
    e.dispose()


def test_upgrade_head_matches_models(eng):
    upgrade(eng)
    assert _diff(eng) == []


def test_adopts_phase1_database(eng):
    # Phase 1 created tables directly; simulate that with revision 0001's schema plus a row.
    upgrade(eng, "0001")
    with eng.begin() as c:
        c.execute(text("DROP TABLE alembic_version"))
        fam, user, vp = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
        c.execute(text("INSERT INTO families (id, name, created_at) VALUES (:i, 'F', CURRENT_TIMESTAMP)"), {"i": fam.hex})
        c.execute(
            text("INSERT INTO users (id, email, display_name, password_hash, family_id, created_at, pin_failed_attempts) "
                 "VALUES (:i, 'a@x.com', 'A', 'h', :f, CURRENT_TIMESTAMP, 0)"),
            {"i": user.hex, "f": fam.hex},
        )
        c.execute(
            text("INSERT INTO voiceprints (id, user_id, embedding, model, speech_seconds, consent_phrase, consented_at, created_at) "
                 "VALUES (:i, :u, :e, 'resemblyzer-ge2e-256', 10, 'p', CURRENT_TIMESTAMP, CURRENT_TIMESTAMP)"),
            {"i": vp.hex, "u": user.hex, "e": b"\x00" * 1024},
        )
    upgrade(eng)
    assert "alembic_version" in inspect(eng).get_table_names()
    assert _diff(eng) == []
    with eng.connect() as c:
        row = c.execute(text("SELECT embedding, embedding_narrowband FROM voiceprints")).one()
        assert len(row[0]) == 1024 and row[1] is None  # kept; narrowband needs re-enrollment
