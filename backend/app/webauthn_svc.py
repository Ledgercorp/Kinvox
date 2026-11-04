"""WebAuthn ceremonies and the trusted-device verification protocol (Path A).

All cryptography and structure parsing is done by py_webauthn (BSD-3-Clause,
Duo Labs / Cisco). This module only owns state: which challenge belongs to whom,
for how long, and what a verified assertion means for a verification request.

Two uses of the same primitives, kept separate (docs/CRYPTOGRAPHIC_IDENTITY.md):
  * login ceremonies authenticate a user to Kinvox;
  * respond ceremonies prove, to another family member, that a trusted
    credential of the claimed person actively answered a specific request.
"""

import base64
import hashlib
import secrets
import uuid
from datetime import datetime, timedelta, timezone

from fastapi import HTTPException, status
from sqlalchemy import select, update
from sqlalchemy.orm import Session
from webauthn import (
    generate_authentication_options,
    generate_registration_options,
    options_to_json,
    verify_authentication_response,
    verify_registration_response,
)
from webauthn.helpers.exceptions import InvalidAuthenticationResponse, InvalidRegistrationResponse
from webauthn.helpers.structs import (
    AuthenticatorSelectionCriteria,
    PublicKeyCredentialDescriptor,
    ResidentKeyRequirement,
    UserVerificationRequirement,
)

from .audit import audit
from .config import get_settings
from .models import (
    MEMBER_ACTIVE,
    VR_CANCELLED,
    VR_DELIVERED,
    VR_EXPIRED,
    VR_REQUESTED,
    VR_RESPONDED,
    VR_VERIFIED,
    User,
    VerificationRequest,
    WebAuthnCeremony,
    WebAuthnCredential,
)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _b64url(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).rstrip(b"=").decode()


def active_credentials(db: Session, user_id: uuid.UUID) -> list[WebAuthnCredential]:
    return list(db.scalars(select(WebAuthnCredential).where(WebAuthnCredential.user_id == user_id, WebAuthnCredential.revoked_at.is_(None))))


def _new_ceremony(db: Session, kind: str, user_id: uuid.UUID | None, request: VerificationRequest | None = None) -> WebAuthnCeremony:
    s = get_settings()
    challenge = secrets.token_bytes(32)
    if request is not None:
        # Bind the WebAuthn challenge to this request: an assertion made for request A cannot
        # be presented for request B, and the signed challenge commits to the request nonce.
        challenge = hashlib.sha256(
            b"kinvox-vr-v2:" + request.id.bytes + request.nonce
            + request.interaction_context.encode("ascii") + b":" + challenge
        ).digest()
    c = WebAuthnCeremony(kind=kind, user_id=user_id, challenge=challenge,
                         verification_request_id=request.id if request else None,
                         expires_at=_now() + timedelta(seconds=s.webauthn_ceremony_ttl_seconds))
    db.add(c)
    db.flush()
    return c


def _consume_ceremony(db: Session, ceremony_id: uuid.UUID, kind: str, user_id: uuid.UUID | None) -> WebAuthnCeremony:
    """Atomically consume a challenge. Concurrent copies cannot both win."""
    now = _now()
    stmt = update(WebAuthnCeremony).where(
        WebAuthnCeremony.id == ceremony_id,
        WebAuthnCeremony.kind == kind,
        WebAuthnCeremony.used_at.is_(None),
        WebAuthnCeremony.expires_at > now,
    )
    if user_id is not None:
        stmt = stmt.where(WebAuthnCeremony.user_id == user_id)
    won = db.execute(stmt.values(used_at=now).execution_options(synchronize_session=False)).rowcount == 1
    c = db.get(WebAuthnCeremony, ceremony_id)
    if not won:
        if c is None or c.kind != kind or (user_id is not None and c.user_id != user_id):
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "Unknown ceremony.")
        if c.used_at is not None:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "This challenge was already used.")
        if _aware(c.expires_at) <= now:
            raise HTTPException(status.HTTP_400_BAD_REQUEST, "This challenge expired.")
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "This challenge is no longer available.")
    return c


# --------------------------------------------------------------------------- registration


def registration_options(db: Session, user: User) -> tuple[WebAuthnCeremony, str]:
    s = get_settings()
    existing = active_credentials(db, user.id)
    c = _new_ceremony(db, "register", user.id)
    opts = generate_registration_options(
        rp_id=s.webauthn_rp_id,
        rp_name=s.webauthn_rp_name,
        user_id=user.id.bytes,
        user_name=user.email,
        user_display_name=user.display_name,
        challenge=c.challenge,
        exclude_credentials=[PublicKeyCredentialDescriptor(id=e.credential_id) for e in existing],
        authenticator_selection=AuthenticatorSelectionCriteria(
            resident_key=ResidentKeyRequirement.PREFERRED,
            user_verification=UserVerificationRequirement.PREFERRED,
        ),
        timeout=s.webauthn_ceremony_ttl_seconds * 1000,
    )
    return c, options_to_json(opts)


def register(db: Session, user: User, ceremony_id: uuid.UUID, credential: dict, nickname: str, request=None) -> WebAuthnCredential:
    s = get_settings()
    c = _consume_ceremony(db, ceremony_id, "register", user.id)
    try:
        v = verify_registration_response(
            credential=credential, expected_challenge=c.challenge, expected_rp_id=s.webauthn_rp_id,
            expected_origin=s.webauthn_origins, require_user_verification=False,
        )
    except InvalidRegistrationResponse as exc:
        audit(db, "passkey_register_failed", family_id=user.family_id, actor_id=user.id, detail={"reason": str(exc)[:200]}, request=request)
        db.commit()
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Passkey registration failed: {exc}")
    if db.scalar(select(WebAuthnCredential).where(WebAuthnCredential.credential_id == v.credential_id)):
        raise HTTPException(status.HTTP_409_CONFLICT, "This passkey is already registered.")
    cred = WebAuthnCredential(
        user_id=user.id, credential_id=v.credential_id, public_key=v.credential_public_key, sign_count=v.sign_count,
        aaguid=str(v.aaguid) if v.aaguid else None,
        transports=",".join(t.value if hasattr(t, "value") else str(t) for t in (credential.get("response", {}).get("transports") or [])) or None,
        backup_eligible=bool(v.credential_backed_up or getattr(v, "credential_backup_eligible", False)),
        backup_state=bool(v.credential_backed_up),
        nickname=nickname[:80] or "Passkey",
    )
    db.add(cred)
    db.flush()
    audit(db, "passkey_registered", family_id=user.family_id, actor_id=user.id, subject_id=user.id,
          detail={"credential": str(cred.id), "aaguid": cred.aaguid, "backup_eligible": cred.backup_eligible,
                  "device_type": v.credential_device_type.value if hasattr(v.credential_device_type, "value") else str(v.credential_device_type)},
          request=request)
    return cred


def revoke(db: Session, user: User, cred_id: uuid.UUID, request=None) -> None:
    cred = db.get(WebAuthnCredential, cred_id)
    if cred is None or cred.user_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Passkey not found.")
    if cred.revoked_at is None:
        cred.revoked_at = _now()
        audit(db, "passkey_revoked", family_id=user.family_id, actor_id=user.id, subject_id=user.id, detail={"credential": str(cred.id)}, request=request)


# --------------------------------------------------------------------------- assertions (shared by login and respond)


def _assertion_options(db: Session, kind: str, user: User | None, creds: list[WebAuthnCredential], request: VerificationRequest | None = None):
    s = get_settings()
    c = _new_ceremony(db, kind, user.id if user else None, request)
    opts = generate_authentication_options(
        rp_id=s.webauthn_rp_id, challenge=c.challenge,
        allow_credentials=[PublicKeyCredentialDescriptor(id=x.credential_id) for x in creds],
        user_verification=(UserVerificationRequirement.REQUIRED if kind == "respond"
                           else UserVerificationRequirement.PREFERRED),
        timeout=s.webauthn_ceremony_ttl_seconds * 1000,
    )
    return c, options_to_json(opts)


def _verify_assertion(db: Session, c: WebAuthnCeremony, credential: dict, owner_id: uuid.UUID,
                      require_uv: bool = False) -> WebAuthnCredential:
    """Verify an assertion against one of `owner_id`'s active credentials. Raises on any failure."""
    s = get_settings()
    raw_id = credential.get("rawId") or credential.get("id")
    try:
        cid = base64.urlsafe_b64decode(raw_id + "=" * (-len(raw_id) % 4))
    except Exception:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Malformed credential id.")
    cred = db.scalar(select(WebAuthnCredential).where(WebAuthnCredential.credential_id == cid))
    if cred is None or cred.user_id != owner_id:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Unknown credential for this account.")
    if cred.revoked_at is not None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "This passkey was revoked.")
    try:
        v = verify_authentication_response(
            credential=credential, expected_challenge=c.challenge, expected_rp_id=s.webauthn_rp_id,
            expected_origin=s.webauthn_origins, credential_public_key=cred.public_key,
            credential_current_sign_count=cred.sign_count, require_user_verification=require_uv,
        )
    except InvalidAuthenticationResponse as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Passkey assertion failed: {exc}")
    # Sign counters: py_webauthn rejects a non-increasing counter when the authenticator reports
    # counters at all. Multi-device (synced) passkeys report 0 and are allowed; we record the
    # backup flags so a clone-detection policy can be added later without a schema change.
    cred.sign_count = v.new_sign_count
    cred.backup_state = bool(v.credential_backed_up)
    cred.last_used_at = _now()
    return cred


def login_options(db: Session, user: User):
    creds = active_credentials(db, user.id)
    if not creds:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No passkey registered for this account.")
    return _assertion_options(db, "login", user, creds)


def login_verify(db: Session, user: User, ceremony_id: uuid.UUID, credential: dict, request=None) -> WebAuthnCredential:
    c = _consume_ceremony(db, ceremony_id, "login", user.id)
    cred = _verify_assertion(db, c, credential, user.id)
    audit(db, "passkey_login", family_id=user.family_id, actor_id=user.id, detail={"credential": str(cred.id)}, request=request)
    return cred


# --------------------------------------------------------------------------- verification requests (Path A)


def create_request(db: Session, requester: User, claimed: User, request=None,
                   interaction_context: str = "phone_call") -> VerificationRequest:
    s = get_settings()
    if claimed.id == requester.id:
        raise HTTPException(status.HTTP_409_CONFLICT, "You cannot confirm your own identity to yourself.")
    if claimed.family_id != requester.family_id or claimed.member_status != MEMBER_ACTIVE:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That person is not an active member of your family.")
    if not active_credentials(db, claimed.id):
        raise HTTPException(status.HTTP_409_CONFLICT, f"{claimed.display_name} has no trusted device (passkey) registered.")
    vr = VerificationRequest(
        family_id=requester.family_id, requester_id=requester.id, claimed_id=claimed.id, nonce=secrets.token_bytes(32),
        interaction_context=interaction_context,
        expires_at=_now() + timedelta(seconds=s.verification_request_ttl_seconds),
    )
    db.add(vr)
    db.flush()
    audit(db, "vr_created", family_id=vr.family_id, actor_id=requester.id, subject_id=claimed.id, detail={"request": str(vr.id)}, request=request)
    return vr


def _expire_if_due(db: Session, vr: VerificationRequest) -> None:
    """Expire without overwriting another transaction's response or cancellation."""
    now = _now()
    if vr.status in (VR_REQUESTED, VR_DELIVERED) and _aware(vr.expires_at) <= now:
        db.execute(update(VerificationRequest).where(
            VerificationRequest.id == vr.id,
            VerificationRequest.status.in_([VR_REQUESTED, VR_DELIVERED]),
            VerificationRequest.expires_at <= now,
        ).values(status=VR_EXPIRED).execution_options(synchronize_session=False))
        db.refresh(vr)


def _claim_pending_request(db: Session, request_id: uuid.UUID) -> bool:
    """Atomically claim an active request for one answer, or return False."""
    return db.execute(update(VerificationRequest).where(
        VerificationRequest.id == request_id,
        VerificationRequest.status.in_([VR_REQUESTED, VR_DELIVERED]),
        VerificationRequest.expires_at > _now(),
    ).values(status=VR_RESPONDED, responded_at=_now()).execution_options(synchronize_session=False)).rowcount == 1


def inbox(db: Session, user: User) -> list[VerificationRequest]:
    """Open requests addressed to this user. Reading them marks them DELIVERED."""
    rows = list(db.scalars(select(VerificationRequest).where(
        VerificationRequest.claimed_id == user.id, VerificationRequest.status.in_([VR_REQUESTED, VR_DELIVERED])
    ).order_by(VerificationRequest.created_at.desc())))
    out = []
    for vr in rows:
        _expire_if_due(db, vr)
        if vr.status == VR_REQUESTED:
            db.execute(update(VerificationRequest).where(
                VerificationRequest.id == vr.id, VerificationRequest.status == VR_REQUESTED,
            ).values(status=VR_DELIVERED, delivered_at=_now()))
            db.refresh(vr)
        if vr.status == VR_DELIVERED:
            out.append(vr)
    return out


def respond_options(db: Session, user: User, vr_id: uuid.UUID):
    vr = db.get(VerificationRequest, vr_id)
    if vr is None or vr.claimed_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such request for you.")
    _expire_if_due(db, vr)
    if vr.status not in (VR_REQUESTED, VR_DELIVERED):
        raise HTTPException(status.HTTP_409_CONFLICT, f"This request is {vr.status.lower()}.")
    creds = active_credentials(db, user.id)
    if not creds:
        raise HTTPException(status.HTTP_409_CONFLICT, "You have no passkey registered.")
    if vr.status == VR_REQUESTED:
        db.execute(update(VerificationRequest).where(
            VerificationRequest.id == vr.id, VerificationRequest.status == VR_REQUESTED,
        ).values(status=VR_DELIVERED, delivered_at=_now()))
        db.refresh(vr)
        if vr.status != VR_DELIVERED:
            raise HTTPException(status.HTTP_409_CONFLICT, "This request is no longer pending.")
    return _assertion_options(db, "respond", user, creds, vr)


def respond_verify(db: Session, user: User, vr_id: uuid.UUID, ceremony_id: uuid.UUID, credential: dict, request=None) -> VerificationRequest:
    vr = db.get(VerificationRequest, vr_id)
    if vr is None or vr.claimed_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such request for you.")
    c = _consume_ceremony(db, ceremony_id, "respond", user.id)
    if c.verification_request_id != vr.id:
        # Substitution: a ceremony issued for another request.
        audit(db, "vr_response_rejected", family_id=vr.family_id, actor_id=user.id, detail={"request": str(vr.id), "reason": "ceremony_for_other_request"}, request=request)
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "This challenge does not belong to this request.")
    _expire_if_due(db, vr)
    if vr.status not in (VR_REQUESTED, VR_DELIVERED):
        raise HTTPException(status.HTTP_409_CONFLICT, f"This request is {vr.status.lower()}.")
    if not _claim_pending_request(db, vr.id):
        _expire_if_due(db, vr)
        db.refresh(vr)
        raise HTTPException(status.HTTP_409_CONFLICT, f"This request is {vr.status.lower()}.")
    db.refresh(vr)  # synchronize the successful atomic status claim
    try:
        cred = _verify_assertion(db, c, credential, user.id, require_uv=True)
    except HTTPException as exc:
        vr.status = VR_RESPONDED
        vr.result = {"verified": False, "reason": exc.detail}
        audit(db, "vr_response_rejected", family_id=vr.family_id, actor_id=user.id, detail={"request": str(vr.id), "reason": str(exc.detail)[:200]}, request=request)
        raise
    vr.status = VR_VERIFIED
    vr.responding_credential_id = cred.id
    vr.result = {
        "verified": True, "path": "A", "state": "cryptographically_confirmed",
        "user_verified": True, "interaction_context": vr.interaction_context,
        "credential": str(cred.id), "credential_nickname": cred.nickname, "aaguid": cred.aaguid,
        "backup_eligible": cred.backup_eligible, "backup_state": cred.backup_state, "sign_count": cred.sign_count,
        "rp_id": get_settings().webauthn_rp_id, "verified_at": _now().isoformat(),
        "challenge_b64": _b64url(c.challenge), "nonce_b64": _b64url(vr.nonce),
    }
    audit(db, "vr_verified", family_id=vr.family_id, actor_id=user.id, subject_id=vr.requester_id,
          detail={"request": str(vr.id), "credential": str(cred.id)}, request=request)
    return vr


def cancel(db: Session, requester: User, vr_id: uuid.UUID, request=None) -> VerificationRequest:
    vr = db.get(VerificationRequest, vr_id)
    if vr is None or vr.requester_id != requester.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such request.")
    _expire_if_due(db, vr)
    if db.execute(update(VerificationRequest).where(
        VerificationRequest.id == vr.id,
        VerificationRequest.status.in_([VR_REQUESTED, VR_DELIVERED]),
        VerificationRequest.expires_at > _now(),
    ).values(status=VR_CANCELLED).execution_options(synchronize_session=False)).rowcount == 1:
        audit(db, "vr_cancelled", family_id=vr.family_id, actor_id=requester.id, detail={"request": str(vr.id)}, request=request)
    db.refresh(vr)
    return vr


def reject_request(db: Session, user: User, vr_id: uuid.UUID, request=None) -> VerificationRequest:
    """Account-authenticated negative signal; never a passkey-signed identity proof."""
    vr = db.get(VerificationRequest, vr_id)
    if vr is None or vr.claimed_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such request for you.")
    _expire_if_due(db, vr)
    if not _claim_pending_request(db, vr.id):
        db.refresh(vr)
        raise HTTPException(status.HTTP_409_CONFLICT, f"This request is {vr.status.lower()}.")
    db.refresh(vr)  # the negative claim is now terminal
    vr.result = {"verified": False, "reason": "denied_by_target"}
    audit(db, "vr_denied_by_target", family_id=vr.family_id, actor_id=user.id,
          subject_id=vr.requester_id, detail={"request": str(vr.id)}, request=request)
    return vr


def get_for_requester(db: Session, requester: User, vr_id: uuid.UUID) -> VerificationRequest:
    vr = db.get(VerificationRequest, vr_id)
    if vr is None or vr.requester_id != requester.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such request.")
    _expire_if_due(db, vr)
    return vr
