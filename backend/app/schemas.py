import uuid
from datetime import datetime

from pydantic import BaseModel, EmailStr, Field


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
    enrolled: bool

    @classmethod
    def from_user(cls, user) -> "UserOut":
        return cls(
            id=user.id,
            email=user.email,
            display_name=user.display_name,
            family_id=user.family_id,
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
    enrolled: bool
    enrolled_at: datetime | None


class FamilyOut(BaseModel):
    id: uuid.UUID
    name: str
    has_pin: bool
    pin_updated_at: datetime | None
    is_owner: bool
    members: list[MemberOut]


class PinIn(BaseModel):
    pin: str = Field(pattern=r"^\d{4,8}$")


class PinCheckOut(BaseModel):
    match: bool
    attempts_remaining: int


class InviteOut(BaseModel):
    token: str
    url: str
    expires_at: datetime


class InvitePreviewOut(BaseModel):
    family_name: str
    invited_by: str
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
