import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from . import models  # noqa: F401  (register tables)
from .authn.runtime import get_engine
from .config import get_settings
from .crypto import get_keyring
from .db import SessionLocal, engine
from .routers import auth, families, invites, voice, webauthn

logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if get_settings().auto_migrate:
        from .migrate import upgrade

        upgrade(engine)
    if get_keyring().enabled:
        from .voiceprints import encrypt_legacy_voiceprints

        # Plaintext voiceprints (Phase 1, or written before the key was set) are encrypted before serving.
        # A malformed one stops startup rather than leaving biometric data in plaintext.
        with SessionLocal() as db:
            encrypt_legacy_voiceprints(db)
    get_engine()  # load models at boot, not on the first request
    yield


app = FastAPI(title="Kinvox API", version="0.2.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
for r in (auth.router, families.router, invites.router, voice.router, webauthn.router):
    app.include_router(r)


@app.get("/api/health")
def health() -> dict:
    e = get_engine()
    return {
        "ok": True,
        "speaker_model": e.speaker.name,
        "spoof_detectors": [{"name": d.name, "available": d.available} for d in e.detectors],
        "replay_detector": e.replay_detector.name,
        "calibration": {"version": e.calibration.version, "status": e.calibration.status},
    }
