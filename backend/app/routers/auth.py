from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from ..db import get_db
from ..models import Family, User
from ..schemas import AuthOut, LoginIn, SignupIn, UserOut
from ..security import check_secret, create_token, get_current_user, hash_secret
from .invites import consume_invite

router = APIRouter(prefix="/api", tags=["auth"])


@router.post("/auth/signup", response_model=AuthOut, status_code=201)
def signup(body: SignupIn, db: Session = Depends(get_db)) -> AuthOut:
    email = body.email.lower()
    if db.scalar(select(User).where(User.email == email)):
        raise HTTPException(status.HTTP_409_CONFLICT, "An account with that email already exists.")

    user = User(email=email, display_name=body.display_name.strip(), password_hash=hash_secret(body.password))
    db.add(user)
    db.flush()

    if body.invite_token:
        # Joining via invite link: account creation and joining happen in one step.
        consume_invite(db, body.invite_token, user)
    elif body.family_name and body.family_name.strip():
        family = Family(name=body.family_name.strip(), owner_id=user.id)
        db.add(family)
        db.flush()
        user.family_id = family.id

    db.commit()
    db.refresh(user)
    return AuthOut(token=create_token(user.id), user=UserOut.from_user(user))


@router.post("/auth/login", response_model=AuthOut)
def login(body: LoginIn, db: Session = Depends(get_db)) -> AuthOut:
    user = db.scalar(select(User).where(User.email == body.email.lower()))
    if user is None or not check_secret(body.password, user.password_hash):
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Wrong email or password.")
    return AuthOut(token=create_token(user.id), user=UserOut.from_user(user))


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(get_current_user)) -> UserOut:
    return UserOut.from_user(user)
