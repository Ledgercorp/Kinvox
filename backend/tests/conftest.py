import io
import os
import tempfile

import numpy as np
import pytest
import soundfile as sf

# Must be set before the app is imported. Set KINVOX_TEST_DATABASE_URL to run against Postgres.
os.environ["KINVOX_DATABASE_URL"] = os.environ.get(
    "KINVOX_TEST_DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/kinvox_test.db"
)
os.environ.setdefault("KINVOX_EMBEDDER", "fake")

from fastapi.testclient import TestClient  # noqa: E402

from app.db import Base, engine  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def tone_wav(freq: float, seconds: float, sr: int = 16000) -> bytes:
    t = np.arange(int(seconds * sr)) / sr
    wav = 0.3 * np.sin(2 * np.pi * freq * t) + 0.15 * np.sin(2 * np.pi * 2.5 * freq * t)
    buf = io.BytesIO()
    sf.write(buf, wav.astype(np.float32), sr, format="WAV")
    return buf.getvalue()


def signup(client, email, name="Test", **extra):
    r = client.post(
        "/api/auth/signup", json={"email": email, "password": "password123", "display_name": name, **extra}
    )
    assert r.status_code == 201, r.text
    body = r.json()
    return {"Authorization": f"Bearer {body['token']}"}, body["user"]
