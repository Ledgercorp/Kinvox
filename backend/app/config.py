import os
from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parents[1]
DEV_JWT_SECRET = "dev-only-insecure-secret-change-me-in-prod"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KINVOX_", env_file=".env", extra="ignore")

    env: str = "dev"  # "dev" | "production"
    database_url: str = "postgresql+psycopg://kinvox:kinvox@localhost:5432/kinvox"
    auto_migrate: bool = True  # run Alembic migrations on startup
    jwt_secret: str = DEV_JWT_SECRET
    jwt_ttl_hours: int = 24 * 7
    frontend_url: str = "http://localhost:5173"
    cors_origins: list[str] = ["http://localhost:5173"]

    # Speaker model. Matching thresholds are NOT configured here; they live in the
    # calibration file together with how they were measured.
    # Speaker verifier: "resemblyzer" (Phase 1-3 baseline) | "campplus-voxceleb" (Phase 4 challenger,
    # ECAPA-class) | "titanet-large" | "fake" (tests). Voiceprints are bound to the model name.
    embedder: str = "resemblyzer"
    # Comma-separated spoof detectors: aasist | aasist-l | fake | none. Which ones must clear a
    # clip is decided by calibration.json (spoof_required), not here.
    antispoof: str = "aasist,aasist-l"
    antispoof_weights: str | None = None  # Phase 2 compatibility; registry paths are used
    replay_detector: str = "none"  # "none" | "fake" (tests)
    # Challenge-response ASR: whisper-tiny.en | whisper-base.en | fake | none
    asr: str = "whisper-tiny.en"
    asr_threads: int = 2
    challenge_ttl_seconds: int = 180
    torch_threads: int = 4
    calibration_path: str | None = None  # default: app/authn/calibration.json

    # Minimum *voiced* speech (after silence trimming), in seconds.
    enroll_min_speech_s: float = 8.0
    verify_min_speech_s: float = 2.0
    max_upload_mb: int = 10

    # WebAuthn relying party. Origins must list every scheme://host[:port] the web app is served from.
    webauthn_rp_id: str = "localhost"
    webauthn_rp_name: str = "Kinvox"
    webauthn_origins: list[str] = ["http://localhost:5173"]
    webauthn_ceremony_ttl_seconds: int = 120
    verification_request_ttl_seconds: int = 300

    invite_ttl_days: int = 7
    pin_max_attempts: int = 5
    pin_lockout_minutes: int = 15

    # "N/seconds" sliding windows. In-memory, so per process: run one API worker
    # or move this to Redis before scaling out.
    rate_limit_enabled: bool = True
    trust_forwarded_for: bool = False
    rate_limits: dict[str, str] = {
        "login_ip": "20/300",
        "login_email": "5/300",
        "signup_ip": "10/3600",
        "pin_check_ip": "20/300",
        "pin_check_user": "10/300",
        "invite_preview_ip": "60/300",
        "invite_accept_user": "10/300",
        "enroll_user": "10/3600",
        "verify_user": "30/3600",
        "verify_target": "15/3600",
        "challenge_user": "60/3600",
        "webauthn_ip": "60/300",
        "vr_create_user": "20/3600",
    }


@lru_cache
def get_settings() -> Settings:
    s = Settings()
    if s.env == "production" and s.jwt_secret == DEV_JWT_SECRET:
        raise RuntimeError("KINVOX_JWT_SECRET must be set in production")
    if s.env == "production" and not os.environ.get("KINVOX_EMBEDDING_KEYS"):
        raise RuntimeError("KINVOX_EMBEDDING_KEYS must be set in production (voice embeddings are biometric data)")
    return s
