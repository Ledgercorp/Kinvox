import json
import uuid

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, EmailStr, Field
from typing import Literal
from sqlalchemy import select
from sqlalchemy.orm import Session

from .. import webauthn_svc as svc
from ..db import get_db
from ..models import User, VerificationRequest, WebAuthnCredential
from ..ratelimit import client_ip, enforce
from ..schemas import AuthOut, UserOut
from ..security import check_secret, create_token, get_current_user, require_family

router = APIRouter(prefix="/api", tags=["webauthn"])


class CeremonyOut(BaseModel):
    ceremony_id: uuid.UUID
    options: dict


class RegisterVerifyIn(BaseModel):
    ceremony_id: uuid.UUID
    credential: dict
    nickname: str = Field(default="Passkey", max_length=80)
    password: str  # fresh authentication before adding a trusted credential


class LoginOptionsIn(BaseModel):
    email: EmailStr


class AssertionIn(BaseModel):
    ceremony_id: uuid.UUID
    credential: dict


class LoginVerifyIn(AssertionIn):
    email: EmailStr


class CredentialOut(BaseModel):
    id: uuid.UUID
    nickname: str
    created_at: str
    last_used_at: str | None
    backup_eligible: bool
    aaguid: str | None


class RevokeIn(BaseModel):
    password: str


class VerificationRequestOut(BaseModel):
    id: uuid.UUID
    status: str
    requester: str
    claimed: str
    claimed_id: uuid.UUID
    interaction_context: str
    created_at: str
    expires_at: str
    result: dict | None


def _vr_out(vr: VerificationRequest) -> VerificationRequestOut:
    return VerificationRequestOut(
        id=vr.id, status=vr.status, requester=vr.requester.display_name, claimed=vr.claimed.display_name, claimed_id=vr.claimed_id,
        interaction_context=vr.interaction_context,
        created_at=vr.created_at.isoformat(), expires_at=vr.expires_at.isoformat(),
        result={k: v for k, v in (vr.result or {}).items() if k not in ("challenge_b64", "nonce_b64")} or None,
    )


# --- passkeys: register / list / revoke -------------------------------------------------


@router.post("/webauthn/register/options", response_model=CeremonyOut)
def register_options(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> CeremonyOut:
    enforce("webauthn_ip", client_ip(request))
    c, opts = svc.registration_options(db, user)
    db.commit()
    return CeremonyOut(ceremony_id=c.id, options=json.loads(opts))


@router.post("/webauthn/register/verify", response_model=CredentialOut, status_code=201)
def register_verify(body: RegisterVerifyIn, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> CredentialOut:
    enforce("webauthn_ip", client_ip(request))
    if not check_secret(body.password, user.password_hash):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Enter your password to add a passkey.")
    cred = svc.register(db, user, body.ceremony_id, body.credential, body.nickname, request)
    db.commit()
    return _cred_out(cred)


def _cred_out(c: WebAuthnCredential) -> CredentialOut:
    return CredentialOut(id=c.id, nickname=c.nickname, created_at=c.created_at.isoformat(),
                         last_used_at=c.last_used_at.isoformat() if c.last_used_at else None,
                         backup_eligible=c.backup_eligible, aaguid=c.aaguid)


@router.get("/webauthn/credentials", response_model=list[CredentialOut])
def list_credentials(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> list[CredentialOut]:
    return [_cred_out(c) for c in svc.active_credentials(db, user.id)]


@router.delete("/webauthn/credentials/{cred_id}", status_code=204)
def revoke_credential(cred_id: uuid.UUID, body: RevokeIn, request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> None:
    if not check_secret(body.password, user.password_hash):
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Enter your password to remove a passkey.")
    svc.revoke(db, user, cred_id, request)
    db.commit()


# --- passkeys: login (purpose A) ---------------------------------------------------------


@router.post("/webauthn/login/options", response_model=CeremonyOut)
def login_options(body: LoginOptionsIn, request: Request, db: Session = Depends(get_db)) -> CeremonyOut:
    enforce("webauthn_ip", client_ip(request))
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if user is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No passkey registered for this account.")
    c, opts = svc.login_options(db, user)
    db.commit()
    return CeremonyOut(ceremony_id=c.id, options=json.loads(opts))


@router.post("/webauthn/login/verify", response_model=AuthOut)
def login_verify(body: LoginVerifyIn, request: Request, db: Session = Depends(get_db)) -> AuthOut:
    enforce("webauthn_ip", client_ip(request))
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if user is None:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Unknown ceremony.")
    svc.login_verify(db, user, body.ceremony_id, body.credential, request)
    db.commit()
    return AuthOut(token=create_token(user.id), user=UserOut.from_user(user))


# --- verification requests (purpose B: Path A confirmation) ------------------------------


class VRCreateIn(BaseModel):
    claimed_user_id: uuid.UUID
    # A fixed set of contexts avoids misleading or attacker-controlled free-text prompts.
    interaction_context: Literal["phone_call", "urgent_request", "money_request", "sensitive_info"] = "phone_call"


@router.post("/verification-requests", response_model=VerificationRequestOut, status_code=201)
def create_request(body: VRCreateIn, request: Request, user: User = Depends(require_family), db: Session = Depends(get_db)) -> VerificationRequestOut:
    enforce("vr_create_user", str(user.id))
    claimed = db.get(User, body.claimed_user_id)
    if claimed is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That person is not an active member of your family.")
    vr = svc.create_request(db, user, claimed, request, interaction_context=body.interaction_context)
    db.commit()
    db.refresh(vr)
    return _vr_out(vr)


@router.get("/verification-requests/inbox", response_model=list[VerificationRequestOut])
def my_inbox(user: User = Depends(require_family), db: Session = Depends(get_db)) -> list[VerificationRequestOut]:
    rows = svc.inbox(db, user)
    db.commit()
    return [_vr_out(v) for v in rows]


@router.get("/verification-requests/{vr_id}", response_model=VerificationRequestOut)
def get_request(vr_id: uuid.UUID, user: User = Depends(require_family), db: Session = Depends(get_db)) -> VerificationRequestOut:
    vr = svc.get_for_requester(db, user, vr_id)
    db.commit()
    return _vr_out(vr)


@router.post("/verification-requests/{vr_id}/cancel", response_model=VerificationRequestOut)
def cancel_request(vr_id: uuid.UUID, request: Request, user: User = Depends(require_family), db: Session = Depends(get_db)) -> VerificationRequestOut:
    vr = svc.cancel(db, user, vr_id, request)
    db.commit()
    return _vr_out(vr)


@router.post("/verification-requests/{vr_id}/reject", response_model=VerificationRequestOut)
def reject_request(vr_id: uuid.UUID, request: Request, user: User = Depends(require_family), db: Session = Depends(get_db)) -> VerificationRequestOut:
    enforce("webauthn_ip", client_ip(request))
    vr = svc.reject_request(db, user, vr_id, request)
    db.commit()
    return _vr_out(vr)


@router.post("/verification-requests/{vr_id}/respond/options", response_model=CeremonyOut)
def respond_options(vr_id: uuid.UUID, request: Request, user: User = Depends(require_family), db: Session = Depends(get_db)) -> CeremonyOut:
    enforce("webauthn_ip", client_ip(request))
    c, opts = svc.respond_options(db, user, vr_id)
    db.commit()
    return CeremonyOut(ceremony_id=c.id, options=json.loads(opts))


@router.post("/verification-requests/{vr_id}/respond/verify", response_model=VerificationRequestOut)
def respond_verify(vr_id: uuid.UUID, body: AssertionIn, request: Request, user: User = Depends(require_family), db: Session = Depends(get_db)) -> VerificationRequestOut:
    enforce("webauthn_ip", client_ip(request))
    try:
        vr = svc.respond_verify(db, user, vr_id, body.ceremony_id, body.credential, request)
    except HTTPException:
        db.commit()  # the failed response and its audit row are kept
        raise
    db.commit()
    return _vr_out(vr)
