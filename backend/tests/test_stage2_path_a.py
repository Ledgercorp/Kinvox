"""Phase 7 Stage 2 Path A security regression tests.

The verified device assertion is distinct from caller authenticity.  Denial is
an account action (not a cryptographic identity proof); it can only prevent a
positive confirmation.
"""
import uuid
from datetime import datetime, timedelta, timezone

from app.db import SessionLocal
from app.models import VerificationRequest, WebAuthnCeremony

from .softauthn import SoftAuthenticator
from .test_api import family_with_two
from .test_webauthn import PW, register, respond


def _setup(client, phone=None):
    mom_h, _mom, kid_h, kid = family_with_two(client)
    phone = phone or SoftAuthenticator()
    assert register(client, kid_h, phone).status_code == 201
    return mom_h, kid_h, kid, phone


def _request(client, mom_h, kid, **fields):
    return client.post(
        "/api/verification-requests", headers=mom_h,
        json={"claimed_user_id": kid["id"], **fields},
    )


def test_context_is_exposed_to_both_parties_and_recorded(client):
    mom_h, kid_h, kid, phone = _setup(client)
    r = _request(client, mom_h, kid, interaction_context="money_request")
    assert r.status_code == 201, r.text
    vr = r.json()
    assert vr["interaction_context"] == "money_request"
    inbox = client.get("/api/verification-requests/inbox", headers=kid_h).json()
    assert inbox[0]["interaction_context"] == "money_request"
    r = respond(client, kid_h, vr["id"], phone)
    assert r.status_code == 200, r.text
    assert r.json()["interaction_context"] == "money_request"
    assert r.json()["result"]["user_verified"] is True
    assert client.get(f"/api/verification-requests/{vr['id']}", headers=mom_h).json()["interaction_context"] == "money_request"


def test_default_context_maintains_old_client_compatibility(client):
    mom_h, kid_h, kid, phone = _setup(client)
    r = _request(client, mom_h, kid)
    assert r.status_code == 201
    assert r.json()["interaction_context"] == "phone_call"


def test_rejects_unknown_interaction_context(client):
    mom_h, _kid_h, kid, _ = _setup(client)
    assert _request(client, mom_h, kid, interaction_context="arbitrary_code").status_code == 422


def test_responder_can_explicitly_reject_but_requester_and_stranger_cannot(client):
    mom_h, kid_h, kid, phone = _setup(client)
    vr = _request(client, mom_h, kid, interaction_context="urgent_request").json()
    path = f"/api/verification-requests/{vr['id']}/reject"
    assert client.post(path, headers=mom_h).status_code == 404
    assert client.get(f"/api/verification-requests/{vr['id']}", headers=mom_h).json()["status"] == "REQUESTED"
    rejected = client.post(path, headers=kid_h)
    assert rejected.status_code == 200, rejected.text
    assert rejected.json()["status"] == "RESPONDED"
    assert rejected.json()["result"]["verified"] is False
    assert rejected.json()["result"]["reason"] == "denied_by_target"
    seen = client.get(f"/api/verification-requests/{vr['id']}", headers=mom_h).json()
    assert seen["status"] == "RESPONDED"
    assert seen["result"]["reason"] == "denied_by_target"
    assert client.post(path, headers=kid_h).status_code == 409
    assert client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=kid_h).status_code == 409
    assert client.get("/api/verification-requests/inbox", headers=kid_h).json() == []


def test_reject_must_not_override_cancelled_expired_or_verified(client):
    mom_h, kid_h, kid, phone = _setup(client)
    cancelled = _request(client, mom_h, kid).json()
    assert client.post(f"/api/verification-requests/{cancelled['id']}/cancel", headers=mom_h).status_code == 200
    assert client.post(f"/api/verification-requests/{cancelled['id']}/reject", headers=kid_h).status_code == 409

    expired = _request(client, mom_h, kid).json()
    with SessionLocal() as db:
        row = db.get(VerificationRequest, uuid.UUID(expired["id"]))
        row.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()
    assert client.post(f"/api/verification-requests/{expired['id']}/reject", headers=kid_h).status_code == 409

    verified = _request(client, mom_h, kid).json()
    assert respond(client, kid_h, verified["id"], phone).status_code == 200
    assert client.post(f"/api/verification-requests/{verified['id']}/reject", headers=kid_h).status_code == 409
    assert client.get(f"/api/verification-requests/{verified['id']}", headers=mom_h).json()["status"] == "VERIFIED"


def test_uv_absent_device_must_never_confirm(client):
    phone = SoftAuthenticator(user_verified=False)
    mom_h, kid_h, kid, phone = _setup(client, phone)
    vr = _request(client, mom_h, kid).json()
    o = client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=kid_h)
    assert o.status_code == 200, o.text
    data = o.json()
    assert data["options"]["userVerification"] == "required"
    assertion = phone.get(data["options"])
    r = client.post(f"/api/verification-requests/{vr['id']}/respond/verify", headers=kid_h,
                    json={"ceremony_id": data["ceremony_id"], "credential": assertion})
    assert r.status_code == 400, r.text
    result = client.get(f"/api/verification-requests/{vr['id']}", headers=mom_h).json()
    assert result["status"] == "RESPONDED"
    assert result["result"]["verified"] is False


def test_multiple_ceremonies_for_one_request_can_only_verify_once(client):
    mom_h, kid_h, kid, phone = _setup(client)
    vr = _request(client, mom_h, kid).json()
    path = f"/api/verification-requests/{vr['id']}"
    a = client.post(path + "/respond/options", headers=kid_h).json()
    b = client.post(path + "/respond/options", headers=kid_h).json()
    assert a["ceremony_id"] != b["ceremony_id"]
    assert client.post(path + "/respond/verify", headers=kid_h,
                       json={"ceremony_id": a["ceremony_id"], "credential": phone.get(a["options"])}).status_code == 200
    assert client.post(path + "/respond/verify", headers=kid_h,
                       json={"ceremony_id": b["ceremony_id"], "credential": phone.get(b["options"])}).status_code == 409
    assert client.get(path, headers=mom_h).json()["status"] == "VERIFIED"


def test_revoke_after_challenge_issued_cannot_verify(client):
    mom_h, kid_h, kid, phone = _setup(client)
    vr = _request(client, mom_h, kid).json()
    path = f"/api/verification-requests/{vr['id']}"
    options = client.post(path + "/respond/options", headers=kid_h).json()
    assertion = phone.get(options["options"])
    cred = client.get("/api/webauthn/credentials", headers=kid_h).json()[0]
    revoke = client.request("DELETE", f"/api/webauthn/credentials/{cred['id']}",
                            headers=kid_h, json={"password": PW})
    assert revoke.status_code == 204
    r = client.post(path + "/respond/verify", headers=kid_h,
                    json={"ceremony_id": options["ceremony_id"], "credential": assertion})
    assert r.status_code in (400, 409)
    assert client.get(path, headers=mom_h).json()["status"] != "VERIFIED"


def test_atomic_pending_state_claim_is_one_shot(client):
    from app.webauthn_svc import _claim_pending_request
    mom_h, kid_h, kid, phone = _setup(client)
    vr = _request(client, mom_h, kid).json()
    request_id = uuid.UUID(vr["id"])
    with SessionLocal() as db:
        assert _claim_pending_request(db, request_id) is True
        db.commit()
    with SessionLocal() as db:
        assert _claim_pending_request(db, request_id) is False
        db.commit()
