"""Structured evidence produced by every security signal.

Each detector reports what ran, on which exact model, with which thresholds,
and why it could not run when it could not. The engine reasons over these
records; nothing here is a decision.
"""

from dataclasses import asdict, dataclass, field
from typing import Any

# Signal status values shared by all detectors.
OK = "ok"
UNAVAILABLE = "unavailable"  # model not loaded / artifact missing
ERROR = "error"  # ran and raised
SKIPPED = "skipped"  # engine chose not to run it (e.g. poor audio)
NOT_APPLICABLE = "not_applicable"  # no calibration for this channel, etc.

# Replay statuses. UNKNOWN never counts as CLEAR.
REPLAY_CLEAR = "REPLAY_CLEAR"
REPLAY_SUSPECTED = "REPLAY_SUSPECTED"
REPLAY_UNKNOWN = "REPLAY_UNKNOWN"

# Challenge statuses.
CHALLENGE_PASSED = "passed"
CHALLENGE_FAILED = "failed"  # speech recognised but it is not the challenge
CHALLENGE_ASR_FAILED = "asr_failed"  # nothing usable recognised: recognition failure, not an authentication failure
CHALLENGE_EXPIRED = "expired"
CHALLENGE_USED = "already_used"
CHALLENGE_NOT_REQUESTED = "not_requested"
CHALLENGE_UNAVAILABLE = "unavailable"  # ASR model not loaded


def _round(x: Any, nd: int = 4) -> Any:
    if isinstance(x, float):
        return round(x, nd)
    if isinstance(x, dict):
        return {k: _round(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v, nd) for v in x]
    return x


@dataclass
class SignalEvidence:
    signal: str  # "speaker" | "spoof" | "replay" | "challenge"
    model_name: str
    model_version: str | None
    model_hash: str | None
    status: str
    score: float | None = None
    threshold: dict[str, float | None] = field(default_factory=dict)
    calibration_profile: str | None = None
    channel: str | None = None
    failure_reason: str | None = None
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return _round(asdict(self))
