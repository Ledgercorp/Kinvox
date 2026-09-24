import io
import os
import tempfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# Must be set before the app is imported. Set KINVOX_TEST_DATABASE_URL to run against Postgres.
os.environ["KINVOX_DATABASE_URL"] = os.environ.get(
    "KINVOX_TEST_DATABASE_URL", f"sqlite:///{tempfile.gettempdir()}/kinvox_test.db"
)
os.environ.setdefault("KINVOX_EMBEDDER", "fake")
os.environ.setdefault("KINVOX_ANTISPOOF", "fake:aasist,fake:aasist-l")
os.environ["KINVOX_AUTO_MIGRATE"] = "false"
os.environ["KINVOX_RATE_LIMIT_ENABLED"] = "false"
os.environ["KINVOX_CALIBRATION_PATH"] = str(Path(__file__).with_name("calibration_test.json"))

from fastapi.testclient import TestClient  # noqa: E402

from app.authn.runtime import get_engine, set_engine  # noqa: E402
from app.db import Base, engine  # noqa: E402
from app.main import app  # noqa: E402
from app.ratelimit import limiter  # noqa: E402

SR = 16000


@pytest.fixture(autouse=True)
def fresh_db():
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    limiter.reset()
    set_engine(None)  # rebuilt from settings (fake models) on first use
    yield


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


@pytest.fixture
def spoof():
    """Set every fake detector's spoof probability for subsequent checks."""
    dets = get_engine().detectors

    def setter(p: float):
        for d in dets:
            d.fn = lambda wav, p=p: p

    return setter


def voice_like(f0: float, seconds: float, seed: int = 0) -> np.ndarray:
    """Harmonic, syllable-modulated signal that webrtcvad treats as speech."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = sum((1 / k) * np.sin(2 * np.pi * f0 * k * t * (1 + 0.02 * np.sin(2 * np.pi * 3 * t))) for k in range(1, 40) if f0 * k < 7500)
    env = (0.3 + 0.7 * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) ** 2) * (np.sin(2 * np.pi * 0.5 * t) > -0.8)
    x = 0.3 * x * env / np.max(np.abs(x * env))
    return (x + 0.003 * rng.standard_normal(len(t))).astype(np.float32)


def wav_bytes(wav: np.ndarray, sr: int = SR) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wav, sr, format="WAV")
    return buf.getvalue()


def signup(client, email, name="Test", **extra):
    r = client.post(
        "/api/auth/signup", json={"email": email, "password": "password123", "display_name": name, **extra}
    )
    assert r.status_code == 201, r.text
    body = r.json()
    return {"Authorization": f"Bearer {body['token']}"}, body["user"]
