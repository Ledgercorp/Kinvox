import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Invite, User
from ..ratelimit import client_ip, enforce
from ..schemas import InviteListItem, InviteOut, InvitePreviewOut, UserOut
from ..security import get_current_user, require_family

router = APIRouter(prefix="/api/invites", tags=["invites"])


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _url(token: str) -> str:
    return f"{get_settings().frontend_url.rstrip('/')}/join/{token}"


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
        url=_url(invite.token),
        expires_at=invite.expires_at,
    )


@router.get("", response_model=list[InviteListItem])
def list_invites(user: User = Depends(require_family), db: Session = Depends(get_db)) -> list[InviteListItem]:
    now = datetime.now(timezone.utc)
    invites = db.scalars(
        select(Invite).where(Invite.family_id == user.family_id, Invite.revoked_at.is_(None)).order_by(Invite.created_at.desc())
    )
    return [
        InviteListItem(token=i.token, url=_url(i.token), created_by=i.created_by.display_name, uses=i.uses, expires_at=i.expires_at)
        for i in invites
        if _aware(i.expires_at) > now
    ]


@router.delete("/{token}", status_code=204)
def revoke_invite(token: str, user: User = Depends(require_family), db: Session = Depends(get_db)) -> None:
    invite = db.scalar(select(Invite).where(Invite.token == token, Invite.family_id == user.family_id))
    if invite is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Invite not found.")
    if user.id not in (invite.created_by_id, user.family.owner_id):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the owner or the person who made the link can revoke it.")
    if invite.revoked_at is None:
        invite.revoked_at = datetime.now(timezone.utc)
        db.commit()


@router.get("/{token}", response_model=InvitePreviewOut)
def preview_invite(token: str, request: Request, db: Session = Depends(get_db)) -> InvitePreviewOut:
    """Public: lets the join page show "Join the Smith family" before sign-in."""
    enforce("invite_preview_ip", client_ip(request))
    invite = _valid_invite(db, token)
    return InvitePreviewOut(
        family_name=invite.family.name,
        invited_by=invite.created_by.display_name,
        member_count=len(invite.family.members),
    )


@router.post("/{token}/accept", response_model=UserOut)
def accept_invite(token: str, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> UserOut:
    enforce("invite_accept_user", str(user.id))
    consume_invite(db, token, user)
    db.commit()
    db.refresh(user)
    return UserOut.from_user(user)
