import uuid
from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, LargeBinary, String, Uuid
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
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    members: Mapped[list["User"]] = relationship(
        back_populates="family", foreign_keys="User.family_id", order_by="User.created_at"
    )


class User(Base):
    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    email: Mapped[str] = mapped_column(String(320), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(80))
    password_hash: Mapped[str] = mapped_column(String(128))
    family_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, ForeignKey("families.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    # Simple PIN brute-force guard, per user doing the checking.
    pin_failed_attempts: Mapped[int] = mapped_column(Integer, default=0)
    pin_locked_until: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))

    family: Mapped[Family | None] = relationship(back_populates="members", foreign_keys=[family_id])
    voiceprint: Mapped["Voiceprint | None"] = relationship(back_populates="user", uselist=False)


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
    embedding: Mapped[bytes | None] = mapped_column(LargeBinary)  # float32, L2-normalised
    embedding_narrowband: Mapped[bytes | None] = mapped_column(LargeBinary)
    enroll_channel: Mapped[str | None] = mapped_column(String(16))
    enroll_evidence: Mapped[dict | None] = mapped_column(JSON)
    model: Mapped[str] = mapped_column(String(64))
    speech_seconds: Mapped[float] = mapped_column(Float)
    consent_phrase: Mapped[str] = mapped_column(String(500))
    consented_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    user: Mapped[User] = relationship(back_populates="voiceprint")


class Invite(Base):
    __tablename__ = "invites"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    token: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    family_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("families.id"))
    created_by_id: Mapped[uuid.UUID] = mapped_column(Uuid, ForeignKey("users.id"))
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    uses: Mapped[int] = mapped_column(Integer, default=0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    family: Mapped[Family] = relationship()
    created_by: Mapped[User] = relationship()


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
