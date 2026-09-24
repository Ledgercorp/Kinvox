import uuid
from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy.orm import Session

from ..audit import audit
from ..config import get_settings
from ..db import get_db
from ..models import MEMBER_ACTIVE, MEMBER_PENDING, MEMBER_REJECTED, Family, Invite, User
from ..ratelimit import client_ip, enforce
from ..schemas import ApproveIn, FamilyCreateIn, FamilyOut, MemberOut, PinCheckOut, PinIn
from ..security import DUMMY_HASH, check_secret, get_current_user, hash_secret, normalise_pin, require_family, require_owner

router = APIRouter(prefix="/api/families", tags=["families"])


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def member_out(m: User, family: Family) -> MemberOut:
    invite = m.joined_via_invite
    return MemberOut(
        id=m.id,
        display_name=m.display_name,
        is_owner=family.owner_id == m.id,
        status=m.member_status,
        enrolled=m.voiceprint is not None,
        enrolled_at=m.voiceprint.created_at if m.voiceprint else None,
        voiceprint_version=m.voiceprint.version if m.voiceprint else None,
        joined_at=m.created_at,
        invited_by=invite.created_by.display_name if invite else None,
        invite_intended_name=invite.intended_name if invite else None,
        approved_by=m.approved_by.display_name if m.approved_by else None,
        has_passkey=any(c.revoked_at is None for c in m.webauthn_credentials),
    )


def family_out(family: Family, viewer: User) -> FamilyOut:
    members = [m for m in family.members if m.member_status == MEMBER_ACTIVE]
    pending = [m for m in family.members if m.member_status == MEMBER_PENDING]
    return FamilyOut(
        id=family.id,
        name=family.name,
        has_pin=family.pin_hash is not None,
        pin_updated_at=family.pin_updated_at,
        is_owner=family.owner_id == viewer.id,
        my_status=viewer.member_status,
        members=[member_out(m, family) for m in members],
        pending=[member_out(m, family) for m in pending],
    )


@router.post("", response_model=FamilyOut, status_code=201)
def create_family(
    body: FamilyCreateIn, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)
) -> FamilyOut:
    if user.family_id is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "You already belong to a family.")
    family = Family(name=body.name.strip(), owner_id=user.id)
    db.add(family)
    db.flush()
    user.family_id = family.id
    user.member_status = MEMBER_ACTIVE
    audit(db, "family_created", family_id=family.id, actor_id=user.id, request=request)
    db.commit()
    db.refresh(family)
    return family_out(family, user)


@router.get("/me", response_model=FamilyOut)
def my_family(user: User = Depends(get_current_user)) -> FamilyOut:
    if user.family_id is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Create or join a family first.")
    family = user.family
    if user.member_status != MEMBER_ACTIVE:
        # Applicants see only that they are waiting; not the member list.
        return FamilyOut(id=family.id, name=family.name, has_pin=False, pin_updated_at=None, is_owner=False,
                         my_status=user.member_status, members=[], pending=[])
    return family_out(family, user)


# --- membership approval --------------------------------------------------------------


@router.post("/me/members/{member_id}/approve", response_model=FamilyOut)
def approve_member(
    member_id: uuid.UUID, body: ApproveIn, request: Request, owner: User = Depends(require_owner), db: Session = Depends(get_db)
) -> FamilyOut:
    """Owner turns an applicant into a trusted identity. They must type the applicant's
    name, so approving is a deliberate confirmation of *who* is being added."""
    member = db.get(User, member_id)
    if member is None or member.family_id != owner.family_id or member.member_status != MEMBER_PENDING:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No pending member with that id.")
    if body.confirm_name.strip().lower() != member.display_name.strip().lower():
        raise HTTPException(422, {"message": "Type the applicant's name exactly to confirm.", "reasons": ["name_mismatch"]})
    invite = member.joined_via_invite
    if invite is not None and invite.intended_name and invite.intended_name.strip().lower() != member.display_name.strip().lower():
        if not body.accept_name_mismatch:
            raise HTTPException(
                409,
                {"message": f"This link was made for {invite.intended_name}, but the applicant calls themselves "
                            f"{member.display_name}.", "reasons": ["invite_intended_name_mismatch"]},
            )
    member.member_status = MEMBER_ACTIVE
    member.approved_by_id = owner.id
    member.approved_at = datetime.now(timezone.utc)
    audit(db, "member_approved", family_id=owner.family_id, actor_id=owner.id, subject_id=member.id,
          detail={"invite_intended_name": invite.intended_name if invite else None,
                  "name_mismatch_accepted": bool(body.accept_name_mismatch)}, request=request)
    db.commit()
    db.refresh(owner.family)
    return family_out(owner.family, owner)


@router.post("/me/members/{member_id}/reject", status_code=204)
def reject_member(member_id: uuid.UUID, request: Request, owner: User = Depends(require_owner), db: Session = Depends(get_db)) -> None:
    member = db.get(User, member_id)
    if member is None or member.family_id != owner.family_id or member.member_status != MEMBER_PENDING:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No pending member with that id.")
    _detach(db, member)
    member.member_status = MEMBER_REJECTED
    audit(db, "member_rejected", family_id=owner.family_id, actor_id=owner.id, subject_id=member.id, request=request)
    db.commit()


@router.delete("/me/members/{member_id}", status_code=204)
def remove_member(member_id: uuid.UUID, request: Request, owner: User = Depends(require_owner), db: Session = Depends(get_db)) -> None:
    """Owner removes someone (e.g. an unknown account that joined via a leaked link)."""
    if member_id == owner.id:
        raise HTTPException(status.HTTP_409_CONFLICT, "The owner can't remove themselves.")
    member = db.get(User, member_id)
    if member is None or member.family_id != owner.family_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That person is not in your family.")
    family_id = owner.family_id
    _detach(db, member)
    member.member_status = MEMBER_REJECTED
    audit(db, "member_removed", family_id=family_id, actor_id=owner.id, subject_id=member.id,
          detail={"had_voiceprint": member.voiceprint is not None}, request=request)
    db.commit()


def _detach(db: Session, member: User) -> None:
    member.family_id = None
    # Their voiceprint can no longer be checked by this family; drop the biometric data.
    if member.voiceprint is not None:
        db.delete(member.voiceprint)
    for inv in db.query(Invite).filter(Invite.created_by_id == member.id, Invite.revoked_at.is_(None)):
        inv.revoked_at = datetime.now(timezone.utc)


# --- family PIN -----------------------------------------------------------------------
# The PIN is an independent channel: nothing here depends on voice results.


def _lockout_minutes(failures: int) -> int:
    """Escalating resistance: nothing for the first 2 misses, then 1, 2, 4, ... minutes, capped at a day."""
    if failures < 3:
        return 0
    return min(2 ** (failures - 3), 24 * 60)


@router.put("/me/pin", status_code=204)
def set_pin(body: PinIn, request: Request, owner: User = Depends(require_owner), db: Session = Depends(get_db)) -> None:
    family = owner.family
    family.pin_hash = hash_secret(normalise_pin(body.pin))
    family.pin_updated_at = datetime.now(timezone.utc)
    family.pin_version += 1
    # A new PIN starts with a clean slate; old lockouts belonged to the old PIN.
    family.pin_failed_attempts = 0
    family.pin_locked_until = None
    audit(db, "pin_changed", family_id=family.id, actor_id=owner.id,
          detail={"pin_version": family.pin_version, "kind": "digits" if body.pin.strip().isdigit() else "passphrase",
                  "length": len(normalise_pin(body.pin))}, request=request)
    db.commit()


@router.post("/me/pin/check", response_model=PinCheckOut)
def check_pin(body: PinIn, request: Request, user: User = Depends(require_family), db: Session = Depends(get_db)) -> PinCheckOut:
    settings = get_settings()
    enforce("pin_check_ip", client_ip(request))
    enforce("pin_check_user", str(user.id))
    family = user.family
    now = datetime.now(timezone.utc)

    locked_until = _aware(family.pin_locked_until)
    if locked_until and locked_until > now:
        audit(db, "pin_check_locked", family_id=family.id, actor_id=user.id, request=request)
        db.commit()
        raise HTTPException(
            status.HTTP_429_TOO_MANY_REQUESTS, "Too many wrong PINs. Try again later.",
            headers={"Retry-After": str(int((locked_until - now).total_seconds()) + 1)},
        )

    # Same bcrypt cost whether or not a PIN exists, so timing does not reveal that.
    ok = check_secret(normalise_pin(body.pin), family.pin_hash or DUMMY_HASH) and family.pin_hash is not None
    if family.pin_hash is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Your family has not set a PIN yet.")

    if ok:
        family.pin_failed_attempts = 0
        family.pin_locked_until = None
        audit(db, "pin_check", family_id=family.id, actor_id=user.id, detail={"result": "match", "pin_version": family.pin_version}, request=request)
        db.commit()
        return PinCheckOut(match=True, attempts_remaining=settings.pin_max_attempts)

    family.pin_failed_attempts += 1
    remaining = max(0, settings.pin_max_attempts - family.pin_failed_attempts)
    minutes = _lockout_minutes(family.pin_failed_attempts)
    if minutes:
        family.pin_locked_until = now + timedelta(minutes=minutes)
    audit(db, "pin_check", family_id=family.id, actor_id=user.id,
          detail={"result": "mismatch", "failures": family.pin_failed_attempts, "lockout_minutes": minutes}, request=request)
    db.commit()
    return PinCheckOut(match=False, attempts_remaining=remaining)
