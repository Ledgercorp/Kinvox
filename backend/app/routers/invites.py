import secrets
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..audit import audit
from ..config import get_settings
from ..db import get_db
from ..models import MEMBER_PENDING, Invite, User
from ..ratelimit import client_ip, enforce
from ..schemas import InviteCreateIn, InviteListItem, InviteOut, InvitePreviewOut, UserOut
from ..security import get_current_user, require_family

router = APIRouter(prefix="/api/invites", tags=["invites"])


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _url(token: str) -> str:
    return f"{get_settings().frontend_url.rstrip('/')}/join/{token}"


def _valid_invite(db: Session, token: str) -> Invite:
    invite = db.scalar(select(Invite).where(Invite.token == token))
    if (
        invite is None
        or invite.revoked_at is not None
        or _aware(invite.expires_at) < datetime.now(timezone.utc)
        or (invite.max_uses is not None and invite.uses >= invite.max_uses)
    ):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This invite link is invalid or has expired.")
    return invite


def consume_invite(db: Session, token: str, user: User, request: Request | None = None) -> Invite:
    """Attach the user to the family as a *pending* member. Approval is a separate, owner-only step."""
    invite = _valid_invite(db, token)
    if user.family_id == invite.family_id:
        return invite
    if user.family_id is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "You already belong to another family.")
    user.family_id = invite.family_id
    user.member_status = MEMBER_PENDING
    user.joined_via_invite_id = invite.id
    invite.uses += 1
    audit(db, "member_applied", family_id=invite.family_id, actor_id=user.id, subject_id=user.id,
          detail={"invite_intended_name": invite.intended_name, "applicant_name": user.display_name}, request=request)
    return invite


@router.post("", response_model=InviteOut, status_code=201)
def create_invite(
    body: InviteCreateIn | None = None, request: Request = None, user: User = Depends(require_family), db: Session = Depends(get_db)
) -> InviteOut:
    settings = get_settings()
    body = body or InviteCreateIn()
    # Per-person invites (intended_name + single use) are the recommended default; a
    # general multi-use link is still allowed for group chats.
    invite = Invite(
        token=secrets.token_urlsafe(16),
        family_id=user.family_id,
        created_by_id=user.id,
        intended_name=body.intended_name.strip() if body.intended_name else None,
        max_uses=body.max_uses if body.max_uses else (1 if body.intended_name else None),
        expires_at=datetime.now(timezone.utc) + timedelta(days=settings.invite_ttl_days),
    )
    db.add(invite)
    audit(db, "invite_created", family_id=user.family_id, actor_id=user.id,
          detail={"intended_name": invite.intended_name, "max_uses": invite.max_uses}, request=request)
    db.commit()
    return InviteOut(token=invite.token, url=_url(invite.token), expires_at=invite.expires_at,
                     intended_name=invite.intended_name, max_uses=invite.max_uses)


@router.get("", response_model=list[InviteListItem])
def list_invites(user: User = Depends(require_family), db: Session = Depends(get_db)) -> list[InviteListItem]:
    now = datetime.now(timezone.utc)
    invites = db.scalars(
        select(Invite).where(Invite.family_id == user.family_id, Invite.revoked_at.is_(None)).order_by(Invite.created_at.desc())
    )
    return [
        InviteListItem(token=i.token, url=_url(i.token), created_by=i.created_by.display_name, uses=i.uses,
                       expires_at=i.expires_at, intended_name=i.intended_name, max_uses=i.max_uses)
        for i in invites
        if _aware(i.expires_at) > now and (i.max_uses is None or i.uses < i.max_uses)
    ]


@router.delete("/{token}", status_code=204)
def revoke_invite(token: str, request: Request, user: User = Depends(require_family), db: Session = Depends(get_db)) -> None:
    invite = db.scalar(select(Invite).where(Invite.token == token, Invite.family_id == user.family_id))
    if invite is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Invite not found.")
    if user.id not in (invite.created_by_id, user.family.owner_id):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the owner or the person who made the link can revoke it.")
    if invite.revoked_at is None:
        invite.revoked_at = datetime.now(timezone.utc)
        audit(db, "invite_revoked", family_id=user.family_id, actor_id=user.id, request=request)
        db.commit()


@router.get("/{token}", response_model=InvitePreviewOut)
def preview_invite(token: str, request: Request, db: Session = Depends(get_db)) -> InvitePreviewOut:
    """Public: lets the join page show "Join the Smith family" before sign-in."""
    enforce("invite_preview_ip", client_ip(request))
    invite = _valid_invite(db, token)
    return InvitePreviewOut(
        family_name=invite.family.name,
        invited_by=invite.created_by.display_name,
        intended_name=invite.intended_name,
        member_count=sum(1 for m in invite.family.members if m.member_status == "active"),
    )


@router.post("/{token}/accept", response_model=UserOut)
def accept_invite(token: str, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> UserOut:
    enforce("invite_accept_user", str(user.id))
    consume_invite(db, token, user, request)
    db.commit()
    db.refresh(user)
    return UserOut.from_user(user)
