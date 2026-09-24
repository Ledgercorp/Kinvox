import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Invite, User
from ..schemas import InviteOut, InvitePreviewOut, UserOut
from ..security import get_current_user, require_family

router = APIRouter(prefix="/api/invites", tags=["invites"])


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _valid_invite(db: Session, token: str) -> Invite:
    invite = db.scalar(select(Invite).where(Invite.token == token))
    if invite is None or invite.revoked_at is not None or _aware(invite.expires_at) < datetime.now(timezone.utc):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This invite link is invalid or has expired.")
    return invite


def consume_invite(db: Session, token: str, user: User) -> Invite:
    invite = _valid_invite(db, token)
    if user.family_id == invite.family_id:
        return invite
    if user.family_id is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "You already belong to another family.")
    user.family_id = invite.family_id
    invite.uses += 1
    return invite


@router.post("", response_model=InviteOut, status_code=201)
def create_invite(user: User = Depends(require_family), db: Session = Depends(get_db)) -> InviteOut:
    settings = get_settings()
    # Multi-use link so it can be dropped into a family group chat.
    invite = Invite(
        token=secrets.token_urlsafe(16),
        family_id=user.family_id,
        created_by_id=user.id,
        expires_at=datetime.now(timezone.utc) + timedelta(days=settings.invite_ttl_days),
    )
    db.add(invite)
    db.commit()
    return InviteOut(
        token=invite.token,
        url=f"{settings.frontend_url.rstrip('/')}/join/{invite.token}",
        expires_at=invite.expires_at,
    )


@router.get("/{token}", response_model=InvitePreviewOut)
def preview_invite(token: str, db: Session = Depends(get_db)) -> InvitePreviewOut:
    """Public: lets the join page show "Join the Smith family" before sign-in."""
    invite = _valid_invite(db, token)
    return InvitePreviewOut(
        family_name=invite.family.name,
        invited_by=invite.created_by.display_name,
        member_count=len(invite.family.members),
    )


@router.post("/{token}/accept", response_model=UserOut)
def accept_invite(token: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> UserOut:
    consume_invite(db, token, user)
    db.commit()
    db.refresh(user)
    return UserOut.from_user(user)
