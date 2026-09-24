import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from ..config import get_settings
from ..db import get_db
from ..models import Family, Invite, User
from ..ratelimit import client_ip, enforce
from ..schemas import FamilyCreateIn, FamilyOut, MemberOut, PinCheckOut, PinIn
from ..security import check_secret, get_current_user, hash_secret, require_family

router = APIRouter(prefix="/api/families", tags=["families"])


def family_out(family: Family, viewer: User) -> FamilyOut:
    return FamilyOut(
        id=family.id,
        name=family.name,
        has_pin=family.pin_hash is not None,
        pin_updated_at=family.pin_updated_at,
        is_owner=family.owner_id == viewer.id,
        members=[
            MemberOut(
                id=m.id,
                display_name=m.display_name,
                is_owner=family.owner_id == m.id,
                enrolled=m.voiceprint is not None,
                enrolled_at=m.voiceprint.created_at if m.voiceprint else None,
            )
            for m in family.members
        ],
    )


@router.post("", response_model=FamilyOut, status_code=201)
def create_family(
    body: FamilyCreateIn, user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> FamilyOut:
    if user.family_id is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "You already belong to a family.")
    family = Family(name=body.name.strip(), owner_id=user.id)
    db.add(family)
    db.flush()
    user.family_id = family.id
    db.commit()
    db.refresh(family)
    return family_out(family, user)


@router.get("/me", response_model=FamilyOut)
def my_family(user: User = Depends(require_family)) -> FamilyOut:
    return family_out(user.family, user)


@router.put("/me/pin", status_code=204)
def set_pin(body: PinIn, user: User = Depends(require_family), db: Session = Depends(get_db)) -> None:
    family = user.family
    if family.owner_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the family owner can change the PIN.")
    family.pin_hash = hash_secret(body.pin)
    family.pin_updated_at = datetime.now(timezone.utc)
    db.commit()


@router.post("/me/pin/check", response_model=PinCheckOut)
def check_pin(
    body: PinIn, request: Request, user: User = Depends(require_family), db: Session = Depends(get_db)
) -> PinCheckOut:
    """The PIN is an independent channel: nothing here depends on voice results."""
    settings = get_settings()
    enforce("pin_check_ip", client_ip(request))
    family = user.family
    if family.pin_hash is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Your family has not set a PIN yet.")

    now = datetime.now(timezone.utc)
    locked_until = user.pin_locked_until
    if locked_until is not None and locked_until.tzinfo is None:  # SQLite drops tzinfo
        locked_until = locked_until.replace(tzinfo=timezone.utc)
    if locked_until and locked_until > now:
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Too many wrong PINs. Try again later.")

    if check_secret(body.pin, family.pin_hash):
        user.pin_failed_attempts = 0
        user.pin_locked_until = None
        db.commit()
        return PinCheckOut(match=True, attempts_remaining=settings.pin_max_attempts)

    user.pin_failed_attempts += 1
    remaining = settings.pin_max_attempts - user.pin_failed_attempts
    if remaining <= 0:
        user.pin_failed_attempts = 0
        user.pin_locked_until = now + timedelta(minutes=settings.pin_lockout_minutes)
        remaining = 0
    db.commit()
    return PinCheckOut(match=False, attempts_remaining=remaining)


@router.delete("/me/members/{member_id}", status_code=204)
def remove_member(member_id: uuid.UUID, user: User = Depends(require_family), db: Session = Depends(get_db)) -> None:
    """Owner removes someone (e.g. an unknown account that joined via a leaked link)."""
    family = user.family
    if family.owner_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the family owner can remove members.")
    if member_id == user.id:
        raise HTTPException(status.HTTP_409_CONFLICT, "The owner can't remove themselves.")
    member = db.get(User, member_id)
    if member is None or member.family_id != family.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That person is not in your family.")
    member.family_id = None
    # Their voiceprint can no longer be checked by this family; drop it rather than keep biometric data around.
    if member.voiceprint is not None:
        db.delete(member.voiceprint)
    # Invites they created stop working.
    for inv in db.query(Invite).filter(Invite.created_by_id == member.id, Invite.revoked_at.is_(None)):
        inv.revoked_at = datetime.now(timezone.utc)
    db.commit()
