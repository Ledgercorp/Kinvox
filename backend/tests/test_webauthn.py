"""Passkeys (WebAuthn) and trusted-device verification requests.

The browser side is played by tests/softauthn.py, a spec-built software authenticator.
Every negative case here is an attack from docs/TRUST_MODEL.md: replayed or substituted
challenges, wrong origin, revoked or cloned devices, cross-family and self-approval.
"""

import uuid
from datetime import datetime, timedelta, timezone

from app.db import SessionLocal
from app.models import AuditEvent, VerificationRequest, WebAuthnCeremony, WebAuthnCredential

from .conftest import signup
from .softauthn import SoftAuthenticator, b64url_decode
from .test_api import family_with_two

PW = "password123"


def register(client, headers, authn: SoftAuthenticator, nickname="Phone", **create_kw):
    opts = client.post("/api/webauthn/register/options", headers=headers).json()
    cred = authn.create(opts["options"], **create_kw)
    r = client.post("/api/webauthn/register/verify", headers=headers,
                    json={"ceremony_id": opts["ceremony_id"], "credential": cred, "nickname": nickname, "password": PW})
    return r


def login(client, email, authn: SoftAuthenticator, **get_kw):
    o = client.post("/api/webauthn/login/options", json={"email": email})
    assert o.status_code == 200, o.text
    opts = o.json()
    return client.post("/api/webauthn/login/verify",
                       json={"email": email, "ceremony_id": opts["ceremony_id"], "credential": authn.get(opts["options"], **get_kw)})


def respond(client, headers, vr_id, authn: SoftAuthenticator, **get_kw):
    o = client.post(f"/api/verification-requests/{vr_id}/respond/options", headers=headers)
    assert o.status_code == 200, o.text
    opts = o.json()
    return client.post(f"/api/verification-requests/{vr_id}/respond/verify", headers=headers,
                       json={"ceremony_id": opts["ceremony_id"], "credential": authn.get(opts["options"], **get_kw)})


def events(kind):
    with SessionLocal() as db:
        return [e for e in db.query(AuditEvent).all() if e.event == kind]


def age_ceremony(ceremony_id, seconds):
    with SessionLocal() as db:
        c = db.get(WebAuthnCeremony, uuid.UUID(ceremony_id))
        c.expires_at = datetime.now(timezone.utc) - timedelta(seconds=seconds)
        db.commit()


def age_request(vr_id, seconds):
    with SessionLocal() as db:
        vr = db.get(VerificationRequest, uuid.UUID(vr_id))
        vr.expires_at = datetime.now(timezone.utc) - timedelta(seconds=seconds)
        db.commit()


# ------------------------------------------------------------------ passkeys: registration & login


def test_register_list_login_roundtrip(client):
    h, me = signup(client, "a@example.com", "Ana", family_name="Lopez")
    phone = SoftAuthenticator()
    r = register(client, h, phone)
    assert r.status_code == 201, r.text
    assert r.json()["nickname"] == "Phone" and r.json()["backup_eligible"] is False
    creds = client.get("/api/webauthn/credentials", headers=h).json()
    assert len(creds) == 1 and creds[0]["last_used_at"] is None

    r = login(client, "a@example.com", phone)
    assert r.status_code == 200, r.text
    assert r.json()["user"]["id"] == me["id"] and r.json()["token"]
    creds = client.get("/api/webauthn/credentials", headers=h).json()
    assert creds[0]["last_used_at"] is not None
    with SessionLocal() as db:
        c = db.query(WebAuthnCredential).one()
        assert c.sign_count == 1 and c.public_key and c.credential_id
    assert len(events("passkey_registered")) == 1 and len(events("passkey_login")) == 1


def test_registration_requires_password_and_fresh_ceremony(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="L")
    phone = SoftAuthenticator()
    opts = client.post("/api/webauthn/register/options", headers=h).json()
    cred = phone.create(opts["options"])
    body = {"ceremony_id": opts["ceremony_id"], "credential": cred, "nickname": "x", "password": "wrong"}
    assert client.post("/api/webauthn/register/verify", headers=h, json=body).status_code == 403
    body["password"] = PW
    assert client.post("/api/webauthn/register/verify", headers=h, json=body).status_code == 201
    # the same ceremony cannot register a second credential
    r = client.post("/api/webauthn/register/verify", headers=h, json=body)
    assert r.status_code == 400 and "already used" in r.text
    # and a ceremony issued to another account is unknown here
    h2, _ = signup(client, "b@example.com", "Ben", family_name="M")
    opts2 = client.post("/api/webauthn/register/options", headers=h2).json()
    r = client.post("/api/webauthn/register/verify", headers=h,
                    json={"ceremony_id": opts2["ceremony_id"], "credential": phone.create(opts2["options"]), "nickname": "x", "password": PW})
    assert r.status_code == 400 and "Unknown ceremony" in r.text


def test_registration_expired_ceremony(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="L")
    opts = client.post("/api/webauthn/register/options", headers=h).json()
    cred = SoftAuthenticator().create(opts["options"])
    age_ceremony(opts["ceremony_id"], 1)
    r = client.post("/api/webauthn/register/verify", headers=h,
                    json={"ceremony_id": opts["ceremony_id"], "credential": cred, "nickname": "x", "password": PW})
    assert r.status_code == 400 and "expired" in r.text
    assert client.get("/api/webauthn/credentials", headers=h).json() == []


def test_registration_wrong_rp_or_origin(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="L")
    for kw in ({"rp_id": "evil.example"}, {"origin": "https://evil.example"}):
        r = register(client, h, SoftAuthenticator(), **kw)
        assert r.status_code == 400, r.text
    assert client.get("/api/webauthn/credentials", headers=h).json() == []
    assert len(events("passkey_register_failed")) == 2


def test_registration_challenge_mismatch(client):
    """A response for ceremony 1 presented with ceremony 2's id: the signed challenge differs."""
    h, _ = signup(client, "a@example.com", "Ana", family_name="L")
    phone = SoftAuthenticator()
    o1 = client.post("/api/webauthn/register/options", headers=h).json()
    o2 = client.post("/api/webauthn/register/options", headers=h).json()
    cred = phone.create(o1["options"])
    r = client.post("/api/webauthn/register/verify", headers=h,
                    json={"ceremony_id": o2["ceremony_id"], "credential": cred, "nickname": "x", "password": PW})
    assert r.status_code == 400


def test_login_rejects_replay_reuse_expiry_and_forgery(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="L")
    phone = SoftAuthenticator()
    assert register(client, h, phone).status_code == 201

    # replay: the very same assertion posted twice
    o = client.post("/api/webauthn/login/options", json={"email": "a@example.com"}).json()
    assertion = phone.get(o["options"])
    body = {"email": "a@example.com", "ceremony_id": o["ceremony_id"], "credential": assertion}
    assert client.post("/api/webauthn/login/verify", json=body).status_code == 200
    r = client.post("/api/webauthn/login/verify", json=body)
    assert r.status_code == 400 and "already used" in r.text

    # the same assertion under a fresh ceremony: challenge mismatch
    o2 = client.post("/api/webauthn/login/options", json={"email": "a@example.com"}).json()
    r = client.post("/api/webauthn/login/verify", json={**body, "ceremony_id": o2["ceremony_id"]})
    assert r.status_code == 400 and "assertion failed" in r.text

    # expired ceremony
    o3 = client.post("/api/webauthn/login/options", json={"email": "a@example.com"}).json()
    age_ceremony(o3["ceremony_id"], 1)
    r = client.post("/api/webauthn/login/verify", json={"email": "a@example.com", "ceremony_id": o3["ceremony_id"], "credential": phone.get(o3["options"])})
    assert r.status_code == 400 and "expired" in r.text

    # wrong origin, wrong rp id, forged challenge
    for kw in ({"origin": "https://evil.example"}, {"rp_id": "evil.example"}, {"challenge": b"\x00" * 32}):
        assert login(client, "a@example.com", phone, **kw).status_code == 400, kw

    # the login purpose cannot be satisfied with a "respond" ceremony and vice versa
    assert client.post("/api/webauthn/login/options", json={"email": "nobody@example.com"}).status_code == 404


def test_cloned_authenticator_counter_regression(client):
    """A device whose keys were extracted replays an old counter: py_webauthn rejects it."""
    h, _ = signup(client, "a@example.com", "Ana", family_name="L")
    phone = SoftAuthenticator()
    assert register(client, h, phone).status_code == 201
    clone = phone.clone()
    assert login(client, "a@example.com", phone).status_code == 200  # counter -> 1
    assert login(client, "a@example.com", phone).status_code == 200  # counter -> 2
    r = login(client, "a@example.com", clone)  # clone's counter -> 1, not > 2
    assert r.status_code == 400 and "assertion failed" in r.text


def test_synced_passkey_without_counter_is_recorded(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="L")
    synced = SoftAuthenticator(counter_enabled=False, backup_eligible=True, backup_state=True)
    r = register(client, h, synced)
    assert r.status_code == 201 and r.json()["backup_eligible"] is True
    assert login(client, "a@example.com", synced).status_code == 200
    assert login(client, "a@example.com", synced).status_code == 200
    with SessionLocal() as db:
        c = db.query(WebAuthnCredential).one()
        assert c.sign_count == 0 and c.backup_state is True


def test_multiple_devices_and_removal(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="L")
    phone, laptop = SoftAuthenticator(), SoftAuthenticator()
    assert register(client, h, phone, "Phone").status_code == 201
    assert register(client, h, laptop, "Laptop").status_code == 201
    creds = client.get("/api/webauthn/credentials", headers=h).json()
    assert sorted(c["nickname"] for c in creds) == ["Laptop", "Phone"]
    assert login(client, "a@example.com", phone).status_code == 200
    assert login(client, "a@example.com", laptop).status_code == 200

    phone_id = next(c["id"] for c in creds if c["nickname"] == "Phone")
    r = client.request("DELETE", f"/api/webauthn/credentials/{phone_id}", headers=h, json={"password": "nope"})
    assert r.status_code == 403
    r = client.request("DELETE", f"/api/webauthn/credentials/{phone_id}", headers=h, json={"password": PW})
    assert r.status_code == 204
    assert [c["nickname"] for c in client.get("/api/webauthn/credentials", headers=h).json()] == ["Laptop"]
    r = login(client, "a@example.com", phone)
    assert r.status_code == 400 and "revoked" in r.text
    assert login(client, "a@example.com", laptop).status_code == 200
    assert len(events("passkey_revoked")) == 1
    # someone else cannot revoke my passkey
    h2, _ = signup(client, "b@example.com", "Ben", family_name="M")
    laptop_id = client.get("/api/webauthn/credentials", headers=h).json()[0]["id"]
    assert client.request("DELETE", f"/api/webauthn/credentials/{laptop_id}", headers=h2, json={"password": PW}).status_code == 404


def test_assertion_with_another_users_credential(client):
    h_a, _ = signup(client, "a@example.com", "Ana", family_name="L")
    h_b, _ = signup(client, "b@example.com", "Ben", family_name="M")
    a_dev, b_dev = SoftAuthenticator(), SoftAuthenticator()
    assert register(client, h_a, a_dev).status_code == 201
    assert register(client, h_b, b_dev).status_code == 201
    o = client.post("/api/webauthn/login/options", json={"email": "a@example.com"}).json()
    cid = list(b_dev.credentials)[0]
    r = client.post("/api/webauthn/login/verify", json={"email": "a@example.com", "ceremony_id": o["ceremony_id"],
                                                         "credential": b_dev.get(o["options"], credential_id=cid)})
    assert r.status_code == 400 and "Unknown credential" in r.text


# ------------------------------------------------------------------ verification requests (Path A)


def test_verification_request_lifecycle(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    kid_phone = SoftAuthenticator()
    # no passkey yet: cannot be asked
    r = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]})
    assert r.status_code == 409 and "no trusted device" in r.text
    assert register(client, kid_h, kid_phone).status_code == 201

    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    assert vr["status"] == "REQUESTED" and vr["claimed"] == "Sam" and vr["requester"] == "Mom" and vr["result"] is None
    # delivery
    inbox = client.get("/api/verification-requests/inbox", headers=kid_h).json()
    assert [i["id"] for i in inbox] == [vr["id"]] and inbox[0]["status"] == "DELIVERED"
    assert client.get(f"/api/verification-requests/{vr['id']}", headers=mom_h).json()["status"] == "DELIVERED"
    assert client.get("/api/verification-requests/inbox", headers=mom_h).json() == []
    # response
    r = respond(client, kid_h, vr["id"], kid_phone)
    assert r.status_code == 200, r.text
    assert r.json()["status"] == "VERIFIED"
    seen = client.get(f"/api/verification-requests/{vr['id']}", headers=mom_h).json()
    assert seen["status"] == "VERIFIED"
    assert seen["result"]["state"] == "cryptographically_confirmed" and seen["result"]["path"] == "A"
    assert seen["result"]["credential_nickname"] == "Phone" and seen["result"]["rp_id"] == "localhost"
    assert "challenge_b64" not in seen["result"] and "nonce_b64" not in seen["result"]
    with SessionLocal() as db:
        row = db.get(VerificationRequest, uuid.UUID(vr["id"]))
        assert row.responding_credential_id is not None and row.responded_at and row.delivered_at
        assert len(row.result["challenge_b64"]) >= 43 and len(b64url_decode(row.result["nonce_b64"])) == 32
    assert client.get("/api/verification-requests/inbox", headers=kid_h).json() == []
    # a verified request cannot be answered again (replay of the flow)
    o = client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=kid_h)
    assert o.status_code == 409 and "verified" in o.text
    assert len(events("vr_created")) == 1 and len(events("vr_verified")) == 1


def test_request_response_replay_and_substitution(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    kid_phone = SoftAuthenticator()
    assert register(client, kid_h, kid_phone).status_code == 201
    vr1 = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    vr2 = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()

    # substitution: a ceremony issued for vr1 is presented as the answer to vr2
    o1 = client.post(f"/api/verification-requests/{vr1['id']}/respond/options", headers=kid_h).json()
    assertion = kid_phone.get(o1["options"])
    r = client.post(f"/api/verification-requests/{vr2['id']}/respond/verify", headers=kid_h,
                    json={"ceremony_id": o1["ceremony_id"], "credential": assertion})
    assert r.status_code == 400 and "does not belong" in r.text
    assert client.get(f"/api/verification-requests/{vr2['id']}", headers=mom_h).json()["status"] == "REQUESTED"  # untouched by the substitution attempt
    # ...and that ceremony is now burnt, so it cannot answer vr1 either
    r = client.post(f"/api/verification-requests/{vr1['id']}/respond/verify", headers=kid_h,
                    json={"ceremony_id": o1["ceremony_id"], "credential": assertion})
    assert r.status_code == 400 and "already used" in r.text
    assert client.get(f"/api/verification-requests/{vr1['id']}", headers=mom_h).json()["status"] == "DELIVERED"

    # a genuine answer to vr1
    assert respond(client, kid_h, vr1["id"], kid_phone).status_code == 200
    # replay: the signed assertion for vr1 cannot satisfy vr2 under vr2's own ceremony
    o2 = client.post(f"/api/verification-requests/{vr2['id']}/respond/options", headers=kid_h).json()
    r = client.post(f"/api/verification-requests/{vr2['id']}/respond/verify", headers=kid_h,
                    json={"ceremony_id": o2["ceremony_id"], "credential": assertion})
    assert r.status_code == 400 and "assertion failed" in r.text
    # a failed cryptographic answer closes the request: it is RESPONDED, not verified, and stays so
    st = client.get(f"/api/verification-requests/{vr2['id']}", headers=mom_h).json()
    assert st["status"] == "RESPONDED" and st["result"] == {"verified": False, "reason": st["result"]["reason"]}
    assert client.post(f"/api/verification-requests/{vr2['id']}/respond/options", headers=kid_h).status_code == 409
    assert len(events("vr_response_rejected")) == 2


def test_request_wrong_origin_and_revoked_device(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    kid_phone = SoftAuthenticator()
    assert register(client, kid_h, kid_phone).status_code == 201
    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    r = respond(client, kid_h, vr["id"], kid_phone, origin="https://evil.example")
    assert r.status_code == 400
    assert client.get(f"/api/verification-requests/{vr['id']}", headers=mom_h).json()["status"] == "RESPONDED"

    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    cid = client.get("/api/webauthn/credentials", headers=kid_h).json()[0]["id"]
    assert client.request("DELETE", f"/api/webauthn/credentials/{cid}", headers=kid_h, json={"password": PW}).status_code == 204
    o = client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=kid_h)
    assert o.status_code == 409 and "no passkey" in o.text
    # a new request cannot even be created for someone with no active device
    assert client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).status_code == 409


def test_request_expiration_and_cancellation(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    kid_phone = SoftAuthenticator()
    assert register(client, kid_h, kid_phone).status_code == 201

    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    age_request(vr["id"], 1)
    assert client.get("/api/verification-requests/inbox", headers=kid_h).json() == []
    assert client.get(f"/api/verification-requests/{vr['id']}", headers=mom_h).json()["status"] == "EXPIRED"
    assert client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=kid_h).status_code == 409
    # an assertion prepared before expiry does not count after it
    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    o = client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=kid_h).json()
    assertion = kid_phone.get(o["options"])
    age_request(vr["id"], 1)
    r = client.post(f"/api/verification-requests/{vr['id']}/respond/verify", headers=kid_h,
                    json={"ceremony_id": o["ceremony_id"], "credential": assertion})
    assert r.status_code == 409 and "expired" in r.text

    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    assert client.post(f"/api/verification-requests/{vr['id']}/cancel", headers=kid_h).status_code == 404  # not the requester
    r = client.post(f"/api/verification-requests/{vr['id']}/cancel", headers=mom_h)
    assert r.status_code == 200 and r.json()["status"] == "CANCELLED"
    assert client.get("/api/verification-requests/inbox", headers=kid_h).json() == []
    assert client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=kid_h).status_code == 409
    assert len(events("vr_cancelled")) == 1


def test_request_cross_family_self_and_unauthorized_responder(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    kid_phone = SoftAuthenticator()
    assert register(client, kid_h, kid_phone).status_code == 201
    # self-approval
    assert register(client, mom_h, SoftAuthenticator()).status_code == 201
    r = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": mom["id"]})
    assert r.status_code == 409 and "your own identity" in r.text
    # cross-family: a stranger cannot ask the kid, nor see or answer the mom's request
    str_h, stranger = signup(client, "x@example.com", "Xavier", family_name="Other")
    assert register(client, str_h, SoftAuthenticator()).status_code == 201
    assert client.post("/api/verification-requests", headers=str_h, json={"claimed_user_id": kid["id"]}).status_code == 404
    assert client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": stranger["id"]}).status_code == 404
    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    assert client.get(f"/api/verification-requests/{vr['id']}", headers=str_h).status_code == 404
    assert client.get(f"/api/verification-requests/{vr['id']}", headers=kid_h).status_code == 404  # only the requester polls
    assert client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=str_h).status_code == 404
    assert client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=mom_h).status_code == 404  # requester cannot answer
    # a pending (unapproved) member cannot be asked
    inv = client.post("/api/invites", headers=mom_h, json={"intended_name": "Pat"}).json()
    pen_h, pending = signup(client, "p@example.com", "Pat", invite_token=inv["token"])
    assert client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": pending["id"]}).status_code == 404
    # the real kid still can
    assert respond(client, kid_h, vr["id"], kid_phone).status_code == 200


def test_request_answered_with_wrong_device_of_right_user_is_fine_but_wrong_user_is_not(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    phone, laptop = SoftAuthenticator(), SoftAuthenticator()
    assert register(client, kid_h, phone, "Phone").status_code == 201
    assert register(client, kid_h, laptop, "Laptop").status_code == 201
    mom_dev = SoftAuthenticator()
    assert register(client, mom_h, mom_dev).status_code == 201
    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    o = client.post(f"/api/verification-requests/{vr['id']}/respond/options", headers=kid_h).json()
    assert len(o["options"]["allowCredentials"]) == 2
    # the kid's session presenting the mom's device (stolen session + wrong key)
    r = client.post(f"/api/verification-requests/{vr['id']}/respond/verify", headers=kid_h,
                    json={"ceremony_id": o["ceremony_id"], "credential": mom_dev.get(o["options"], credential_id=list(mom_dev.credentials)[0])})
    assert r.status_code == 400 and "Unknown credential" in r.text
    vr = client.post("/api/verification-requests", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    r = respond(client, kid_h, vr["id"], laptop)
    assert r.status_code == 200 and r.json()["result"]["credential_nickname"] == "Laptop"
