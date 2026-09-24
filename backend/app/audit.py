"""Audit trail helper. Records who did what to whom, never secrets."""

import uuid

from fastapi import Request
from sqlalchemy.orm import Session

from .models import AuditEvent
from .ratelimit import client_ip

FORBIDDEN_KEYS = {"pin", "password", "embedding", "audio", "token", "secret"}


def audit(
    db: Session,
    event: str,
    *,
    family_id: uuid.UUID | None = None,
    actor_id: uuid.UUID | None = None,
    subject_id: uuid.UUID | None = None,
    detail: dict | None = None,
    request: Request | None = None,
) -> AuditEvent:
    if detail:
        leaked = FORBIDDEN_KEYS & {k.lower() for k in detail}
        assert not leaked, f"audit detail must not contain {leaked}"
    ev = AuditEvent(
        family_id=family_id, actor_id=actor_id, subject_id=subject_id, event=event, detail=detail,
        ip=client_ip(request) if request is not None else None,
    )
    db.add(ev)
    return ev
