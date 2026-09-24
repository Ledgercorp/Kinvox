import hmac
import uuid
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy.orm import Session

from .config import get_settings
from .db import get_db
from .models import MEMBER_ACTIVE, MEMBER_PENDING, User

_bearer = HTTPBearer(auto_error=False)

# bcrypt work factor. 12 is ~250 ms on this CPU: slow enough for a 4-8 digit PIN to matter.
BCRYPT_ROUNDS = 12


def hash_secret(secret: str) -> str:
    return bcrypt.hashpw(secret.encode(), bcrypt.gensalt(BCRYPT_ROUNDS)).decode()


def check_secret(secret: str, hashed: str) -> bool:
    # bcrypt.checkpw recomputes the hash and compares in constant time.
    return bcrypt.checkpw(secret.encode(), hashed.encode())


# Checked when there is nothing to compare against, so the request costs the same bcrypt time.
DUMMY_HASH = hash_secret("kinvox-timing-equaliser")


def normalise_pin(pin: str) -> str:
    """Digits stay as typed; a passphrase is lower-cased with spaces collapsed."""
    pin = pin.strip()
    if pin.isdigit():
        return pin
    return " ".join(pin.lower().split())


def constant_time_equal(a: str, b: str) -> bool:
    return hmac.compare_digest(a.encode(), b.encode())


def create_token(user_id: uuid.UUID) -> str:
    settings = get_settings()
    now = datetime.now(timezone.utc)
    payload = {"sub": str(user_id), "iat": now, "exp": now + timedelta(hours=settings.jwt_ttl_hours)}
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def get_current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    unauthorized = HTTPException(status.HTTP_401_UNAUTHORIZED, "Not signed in.")
    if creds is None:
        raise unauthorized
    try:
        payload = jwt.decode(creds.credentials, get_settings().jwt_secret, algorithms=["HS256"])
        user_id = uuid.UUID(payload["sub"])
    except (jwt.PyJWTError, KeyError, ValueError):
        raise unauthorized
    user = db.get(User, user_id)
    if user is None:
        raise unauthorized
    return user


def require_family(user: User = Depends(get_current_user)) -> User:
    """An *active* member of a family. Pending members are not trusted identities."""
    if user.family_id is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Create or join a family first.")
    if user.member_status == MEMBER_PENDING:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Your family owner hasn't approved you yet.")
    if user.member_status != MEMBER_ACTIVE:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "You are not an active member of this family.")
    return user


def require_owner(user: User = Depends(require_family)) -> User:
    if user.family.owner_id != user.id:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Only the family owner can do that.")
    return user
