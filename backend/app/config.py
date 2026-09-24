from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="KINVOX_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://kinvox:kinvox@localhost:5432/kinvox"
    jwt_secret: str = "dev-only-insecure-secret-change-me-in-prod"
    jwt_ttl_hours: int = 24 * 7
    frontend_url: str = "http://localhost:5173"
    cors_origins: list[str] = ["http://localhost:5173"]

    # Voice matching. Cosine similarity between Resemblyzer d-vectors.
    # Starting point only; tune with scripts/eval_matching.py on real recordings.
    match_threshold: float = 0.80
    embedder: str = "resemblyzer"  # "resemblyzer" | "fake" (tests)

    # Minimum *voiced* speech (after silence trimming), in seconds.
    enroll_min_speech_s: float = 8.0
    verify_min_speech_s: float = 2.0
    max_upload_mb: int = 10

    invite_ttl_days: int = 7
    pin_max_attempts: int = 5
    pin_lockout_minutes: int = 15


@lru_cache
def get_settings() -> Settings:
    return Settings()
