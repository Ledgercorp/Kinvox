import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field, field_validator


class SignupIn(BaseModel):
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)
    display_name: str = Field(min_length=1, max_length=80)
    family_name: str | None = Field(default=None, max_length=120)
    invite_token: str | None = None


class LoginIn(BaseModel):
    email: EmailStr
    password: str


class UserOut(BaseModel):
    id: uuid.UUID
    email: str
    display_name: str
    family_id: uuid.UUID | None
    member_status: str
    enrolled: bool

    @classmethod
    def from_user(cls, user) -> "UserOut":
        return cls(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            family_id=user.family_id,
            member_status=user.member_status,
            enrolled=user.voiceprint is not None,
        )


class AuthOut(BaseModel):
    token: str
    user: UserOut


class FamilyCreateIn(BaseModel):
    name: str = Field(min_length=1, max_length=120)


class MemberOut(BaseModel):
    id: uuid.UUID
    display_name: str
    is_owner: bool
    status: str
    enrolled: bool
    enrolled_at: datetime | None
    voiceprint_version: int | None
    joined_at: datetime
    invited_by: str | None
    invite_intended_name: str | None
    approved_by: str | None
    has_passkey: bool = False  # can be asked to confirm on a trusted device (Path A)


class FamilyOut(BaseModel):
    id: uuid.UUID
    name: str
    has_pin: bool
    pin_updated_at: datetime | None
    is_owner: bool
    my_status: str
    members: list[MemberOut]
    pending: list[MemberOut]


class ApproveIn(BaseModel):
    confirm_name: str = Field(min_length=1, max_length=80)
    accept_name_mismatch: bool = False


class PinIn(BaseModel):
    # 6-8 digits, or a passphrase of at least two words (letters and spaces, 8-48 chars).
    pin: str = Field(min_length=6, max_length=48)

    @field_validator("pin")
    @classmethod
    def _shape(cls, v: str) -> str:
        v = v.strip()
        if v.isdigit():
            if not 6 <= len(v) <= 8:
                raise ValueError("A digit PIN must be 6 to 8 digits.")
            return v
        words = v.split()
        if not (8 <= len(v) <= 48 and len(words) >= 2 and all(w.isalpha() for w in words)):
            raise ValueError("A passphrase must be 2 or more words, letters only, 8 to 48 characters.")
        return v


class PinCheckOut(BaseModel):
    match: bool
    attempts_remaining: int


class InviteCreateIn(BaseModel):
    intended_name: str | None = Field(default=None, max_length=80)  # per-person invite
    max_uses: int | None = Field(default=None, ge=1, le=50)


class InviteOut(BaseModel):
    token: str
    url: str
    expires_at: datetime
    intended_name: str | None
    max_uses: int | None


class InvitePreviewOut(BaseModel):
    family_name: str
    invited_by: str
    intended_name: str | None
    member_count: int


class EnrollOut(BaseModel):
    enrolled_at: datetime
    speech_seconds: float
    model: str
    channel: str


class InviteListItem(BaseModel):
    token: str
    url: str
    created_by: str
    uses: int
    expires_at: datetime
    intended_name: str | None
    max_uses: int | None


class ConsentPhraseOut(BaseModel):
    phrase: str
    min_seconds: float
    max_seconds: float


class VerifyOut(BaseModel):
    check_id: uuid.UUID
    # likely_authentic | could_not_verify | possible_ai_voice | no_match | poor_audio
    outcome: str
    # How strongly the evidence supports "this really is them": moderate | low | none
    authentication_confidence: str
    reasons: list[str]
    claimed_user_id: uuid.UUID
    claimed_display_name: str
    # Full engine evidence (scores, thresholds, quality, models). For the
    # "technical details" view and debugging, not the primary answer.
    details: dict


class ChallengeOut(BaseModel):
    challenge_id: uuid.UUID
    phrase: str
    expires_at: datetime
    ttl_seconds: int


class SessionCreateIn(BaseModel):
    claimed_user_id: uuid.UUID
    mode: str = "quick"  # quick | strong


class SessionStepOut(BaseModel):
    index: int
    kind: str
    status: str  # not_issued | pending | passed | failed | asr_failed | unavailable | expired
    prompt: str | None
    challenge_id: str | None  # only for the step currently awaiting an answer
    transcript: str | None
    match_score: float | None
    latency_seconds: float | None
    audio_seconds: float | None
    engine_outcome: str | None
    verification_log_id: str | None


class ChallengeSessionOut(BaseModel):
    session_id: uuid.UUID
    mode: str
    protocol_version: str
    status: str  # open | passed | failed | inconclusive | expired
    claimed_user_id: uuid.UUID
    current_step: int
    steps: list[SessionStepOut]
    expires_at: datetime
    result: dict | None
