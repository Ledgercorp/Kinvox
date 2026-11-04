import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Uuid
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Family(Base):
    __tablename__ = "families"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(120))
    owner_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", use_alter=True, name="fk_families_owner_id"))
    pin_hash: Mapped[str | None] = mapped_column(String(128))
    pin_updated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    pin_version: Mapped[int] = mapped_column(Integer, default=0)  # bumps on change; resets lockout state
    pin_failed_attempts: Mapped[int] = mapped_column(Integer, default=0)  # family-wide counter (any checker)
    pin_locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    members: Mapped[list["User"]] = relationship(
        back_populates="family", foreign_keys="User.family_id", order_by="User.created_at"
    )


# Family membership states. Only "active" members are trusted identities: they can be
# checked, can check others, and can enrol a voiceprint.
MEMBER_PENDING = "pending"  # joined via a link; not yet approved by the owner
MEMBER_ACTIVE = "active"
MEMBER_REJECTED = "rejected"


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(80))
    password_hash: Mapped[str] = mapped_column(String(128))
    family_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("families.id"), index=True)
    member_status: Mapped[str] = mapped_column(String(16), default=MEMBER_ACTIVE)
    approved_by_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", name="fk_users_approved_by"))
    approved_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    joined_via_invite_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("invites.id", use_alter=True, name="fk_users_joined_via_invite")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    # Simple PIN brute-force guard, per user doing the checking.
    pin_failed_attempts: Mapped[int] = mapped_column(Integer, default=0)
    pin_locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    family: Mapped[Family | None] = relationship(back_populates="members", foreign_keys=[family_id])
    voiceprint: Mapped["Voiceprint | None"] = relationship(back_populates="user", uselist=False, foreign_keys="Voiceprint.user_id")
    approved_by: Mapped["User | None"] = relationship(remote_side="User.id", foreign_keys=[approved_by_id])
    joined_via_invite: Mapped["Invite | None"] = relationship(foreign_keys=[joined_via_invite_id])
    webauthn_credentials: Mapped[list["WebAuthnCredential"]] = relationship(back_populates="user", foreign_keys="WebAuthnCredential.user_id")


class Voiceprint(Base):
    """One active voiceprint per user. Raw audio is never stored, only embeddings.

    `embedding` is the full-band reference (None if the person enrolled over a
    narrowband mic). `embedding_narrowband` is the same enrollment passed through a
    simulated phone channel, used when the clip being checked is phone-quality.
    Phase-1 voiceprints have no narrowband reference until re-enrolled.
    """

    __tablename__ = "voiceprints"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"), unique=True)
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary)  # float32, L2-normalised (AES-GCM when a key is set)
    embedding_narrowband: Mapped[bytes | None] = mapped_column(LargeBinary)
    embedding_key_id: Mapped[str | None] = mapped_column(String(32))  # which KINVOX_EMBEDDING_KEYS entry; None = plaintext
    enroll_channel: Mapped[str | None] = mapped_column(String(16))
    enroll_evidence: Mapped[dict | None] = mapped_column(JSON)
    # Ownership: only the user themselves, while an active member, may create or replace it.
    enrolled_by_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id", name="fk_voiceprints_enrolled_by"))
    version: Mapped[int] = mapped_column(Integer, default=1)  # bumps on every re-enrollment
    model: Mapped[str] = mapped_column(String(64))
    speech_seconds: Mapped[float] = mapped_column(Float)
    consent_phrase: Mapped[str] = mapped_column(String(500))
    consented_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship(back_populates="voiceprint", foreign_keys=[user_id])


class Invite(Base):
    """Invite links. A link only lets someone *apply*: the account it creates is a
    pending member until the owner approves it. `intended_name` (per-person invite)
    records who the link was meant for, so the approver can see a mismatch."""

    __tablename__ = "invites"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    token: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    family_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("families.id"))
    created_by_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"))
    intended_name: Mapped[str | None] = mapped_column(String(80))
    max_uses: Mapped[int | None] = mapped_column(Integer)  # None = unlimited until expiry
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    uses: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    family: Mapped[Family] = relationship()
    created_by: Mapped[User] = relationship(foreign_keys=[created_by_id])


class VerificationLog(Base):
    """Audit trail of verification attempts. `evidence` holds the full engine output
    (scores, thresholds, quality, model versions, reasons); raw audio is not kept."""

    __tablename__ = "verification_logs"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    requested_by_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"))
    claimed_user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"))
    score: Mapped[float | None] = mapped_column(Float)  # speaker similarity
    threshold: Mapped[float | None] = mapped_column(Float)  # speaker accept threshold used
    verdict: Mapped[str] = mapped_column(String(32))  # engine outcome code
    model: Mapped[str] = mapped_column(String(64))
    speech_seconds: Mapped[float] = mapped_column(Float)
    spoof_score: Mapped[float | None] = mapped_column(Float)
    channel: Mapped[str | None] = mapped_column(String(16))
    evidence: Mapped[dict | None] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Challenge(Base):
    """A one-time phrase issued for challenge-response. The phrase itself is kept for
    audit (it is not a secret once spoken); the audio is never stored."""

    __tablename__ = "challenges"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    issued_to_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"), index=True)
    claimed_user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id"))
    phrase: Mapped[str] = mapped_column(String(80))
    issued_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    # Filled when used.
    recognized_text: Mapped[str | None] = mapped_column(String(500))
    match_score: Mapped[float | None] = mapped_column(Float)
    passed: Mapped[bool | None] = mapped_column(Boolean)
    status: Mapped[str | None] = mapped_column(String(32))
    asr_model: Mapped[str | None] = mapped_column(String(64))
    asr_hash: Mapped[str | None] = mapped_column(String(64))
    verification_log_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("verification_logs.id"))
    # Phase 4: a step of a multi-step protocol session (None for a stand-alone quick phrase).
    session_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("challenge_sessions.id", name="fk_challenge_session"), index=True)
    step_index: Mapped[int | None] = mapped_column(Integer)
    kind: Mapped[str | None] = mapped_column(String(16))


class ChallengeSession(Base):
    """Challenge protocol v2 (app/authn/protocol.py): a Quick or Strong Check made of typed steps.
    `protocol` holds the generated steps, `observations` what came back for each, `result` the
    Verifier's evaluation. Audio is never stored; transcripts and timings are."""

    __tablename__ = "challenge_sessions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    issued_to_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"), index=True)
    claimed_user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"))
    mode: Mapped[str] = mapped_column(String(16))
    protocol_version: Mapped[str] = mapped_column(String(8))
    protocol: Mapped[dict] = mapped_column(JSON)
    observations: Mapped[list] = mapped_column(JSON, default=list)
    result: Mapped[dict | None] = mapped_column(JSON)
    status: Mapped[str] = mapped_column(String(16), default="open")
    current_step: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


class AuditEvent(Base):
    """Security-relevant events. Never contains secrets, PINs, audio or embeddings."""

    __tablename__ = "audit_events"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    family_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("families.id"), index=True)
    actor_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id"))
    subject_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id"))
    event: Mapped[str] = mapped_column(String(48), index=True)
    detail: Mapped[dict | None] = mapped_column(JSON)
    ip: Mapped[str | None] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)


# ----------------------------------------------------------------------------- WebAuthn


class WebAuthnCredential(Base):
    """A passkey / security key registered by a user. Only the public key is stored."""

    __tablename__ = "webauthn_credentials"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"), index=True)
    credential_id: Mapped[bytes] = mapped_column(LargeBinary, unique=True)
    public_key: Mapped[bytes] = mapped_column(LargeBinary)  # COSE
    sign_count: Mapped[int] = mapped_column(Integer, default=0)
    aaguid: Mapped[str | None] = mapped_column(String(36))
    transports: Mapped[str | None] = mapped_column(String(120))
    backup_eligible: Mapped[bool] = mapped_column(Boolean, default=False)
    backup_state: Mapped[bool] = mapped_column(Boolean, default=False)
    nickname: Mapped[str] = mapped_column(String(80), default="Passkey")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    last_used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    user: Mapped[User] = relationship(back_populates="webauthn_credentials", foreign_keys=[user_id])


class WebAuthnCeremony(Base):
    """A pending registration / login / verification-response ceremony: one random challenge,
    short-lived, single use."""

    __tablename__ = "webauthn_ceremonies"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    kind: Mapped[str] = mapped_column(String(16))  # register | login | respond
    user_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("users.id"))
    challenge: Mapped[bytes] = mapped_column(LargeBinary)
    verification_request_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("verification_requests.id", name="fk_ceremony_request")
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))


# Verification request states (docs/CRYPTOGRAPHIC_IDENTITY.md).
VR_REQUESTED = "REQUESTED"
VR_DELIVERED = "DELIVERED"
VR_RESPONDED = "RESPONDED"  # a response arrived but did not verify
VR_VERIFIED = "VERIFIED"
VR_EXPIRED = "EXPIRED"
VR_CANCELLED = "CANCELLED"


class VerificationRequest(Base):
    """Alice asks Kinvox to have Bob's trusted device prove it is Bob (Path A)."""

    __tablename__ = "verification_requests"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    family_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("families.id"), index=True)
    requester_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"))
    claimed_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"), index=True)
    status: Mapped[str] = mapped_column(String(16), default=VR_REQUESTED)
    nonce: Mapped[bytes] = mapped_column(LargeBinary)  # bound into the WebAuthn challenge
    interaction_context: Mapped[str] = mapped_column(String(32), default="phone_call")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    delivered_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    responded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    responding_credential_id: Mapped[uuid.UUID | None] = mapped_column(
        Uuid, ForeignKey("webauthn_credentials.id", name="fk_request_credential")
    )
    result: Mapped[dict | None] = mapped_column(JSON)
    requester: Mapped[User] = relationship(foreign_keys=[requester_id])
    claimed: Mapped[User] = relationship(foreign_keys=[claimed_id])
    responding_credential: Mapped["WebAuthnCredential | None"] = relationship(foreign_keys=[responding_credential_id])
