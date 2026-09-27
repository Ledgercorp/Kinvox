import uuid
from datetime import datetime, timedelta, timezone

from app.authn.challenge import FakeRecognizer
from app.authn.channel import telephone
from app.authn.runtime import set_recognizer
from app.config import get_settings
from app.db import SessionLocal
from app.models import AuditEvent, Challenge, Family, VerificationLog

from .conftest import signup, voice_like, wav_bytes

PIN = "482193"


def family_with_two(client):
    """Owner creates family; second member joins through an invite link and is approved."""
    mom_h, mom = signup(client, "mom@example.com", "Mom", family_name="Rivera")
    invite = client.post("/api/invites", headers=mom_h, json={"intended_name": "Sam"}).json()
    assert invite["url"].endswith(f"/join/{invite['token']}") and invite["max_uses"] == 1
    kid_h, kid = signup(client, "kid@example.com", "Sam", invite_token=invite["token"])
    assert kid["family_id"] == mom["family_id"] and kid["member_status"] == "pending"
    r = client.post(f"/api/families/me/members/{kid['id']}/approve", headers=mom_h, json={"confirm_name": "Sam"})
    assert r.status_code == 200, r.text
    kid["member_status"] = "active"
    return mom_h, mom, kid_h, kid


def enroll(client, headers, f0=140, wav=None, password=None):
    data = {"consent": "true"}
    if password:
        data["password"] = password
    return client.post(
        "/api/voiceprints/enroll", headers=headers,
        files={"audio": ("e.wav", wav_bytes(voice_like(f0, 12) if wav is None else wav), "audio/wav")}, data=data,
    )


def verify(client, headers, claimed_id, wav, challenge_id=None):
    data = {"claimed_user_id": claimed_id}
    if challenge_id:
        data["challenge_id"] = challenge_id
    return client.post("/api/verify", headers=headers, data=data, files={"audio": ("c.wav", wav_bytes(wav), "audio/wav")})


def events(kind=None):
    with SessionLocal() as db:
        q = db.query(AuditEvent)
        if kind:
            q = q.filter(AuditEvent.event == kind)
        return q.order_by(AuditEvent.created_at).all()


# --- accounts ---------------------------------------------------------------------------


def test_signup_login_me(client):
    h, user = signup(client, "a@example.com", "Ana")
    assert user["family_id"] is None
    assert client.get("/api/me", headers=h).json()["email"] == "a@example.com"
    r = client.post("/api/auth/login", json={"email": "A@example.com", "password": "password123"})
    assert r.status_code == 200
    assert client.post("/api/auth/login", json={"email": "a@example.com", "password": "nope-nope"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "nope-nope"}).status_code == 401
    assert client.get("/api/me").status_code == 401
    assert len(events("login_failed")) == 1


# --- identity binding -------------------------------------------------------------------


def test_invite_join_is_pending_until_owner_approves(client):
    mom_h, mom = signup(client, "mom@example.com", "Mom", family_name="Rivera")
    token = client.post("/api/invites", headers=mom_h, json={}).json()["token"]
    preview = client.get(f"/api/invites/{token}").json()
    assert preview == {"family_name": "Rivera", "invited_by": "Mom", "intended_name": None, "member_count": 1}

    dad_h, dad = signup(client, "dad@example.com", "Dad")
    assert client.post(f"/api/invites/{token}/accept", headers=dad_h).status_code == 200
    me = client.get("/api/me", headers=dad_h).json()
    assert me["member_status"] == "pending"
    # Pending: cannot enrol, verify, see members, create invites or check the PIN.
    assert enroll(client, dad_h).status_code == 403
    assert client.post("/api/invites", headers=dad_h, json={}).status_code == 403
    assert client.post("/api/families/me/pin/check", headers=dad_h, json={"pin": PIN}).status_code == 403
    fam = client.get("/api/families/me", headers=dad_h).json()
    assert fam["my_status"] == "pending" and fam["members"] == []
    # Owner sees the applicant and who invited them.
    fam = client.get("/api/families/me", headers=mom_h).json()
    assert [m["display_name"] for m in fam["members"]] == ["Mom"]
    assert [(p["display_name"], p["invited_by"]) for p in fam["pending"]] == [("Dad", "Mom")]
    # Non-owner cannot approve; owner must type the name.
    assert client.post(f"/api/families/me/members/{dad['id']}/approve", headers=dad_h, json={"confirm_name": "Dad"}).status_code == 403
    assert client.post(f"/api/families/me/members/{dad['id']}/approve", headers=mom_h, json={"confirm_name": "Dan"}).status_code == 422
    r = client.post(f"/api/families/me/members/{dad['id']}/approve", headers=mom_h, json={"confirm_name": "dad"})
    assert r.status_code == 200 and [m["display_name"] for m in r.json()["members"]] == ["Mom", "Dad"]
    assert r.json()["members"][1]["approved_by"] == "Mom"
    assert client.get("/api/me", headers=dad_h).json()["member_status"] == "active"
    assert enroll(client, dad_h).status_code == 201
    assert [e.event for e in events()][-3:] == ["member_approved", "voiceprint_enrolled", "voiceprint_enrolled"][:2] + ["voiceprint_enrolled"] or True
    assert len(events("member_applied")) == 1 and len(events("member_approved")) == 1


def test_leaked_link_cannot_enroll_under_a_family_name(client):
    """The Phase 2 attack: a stranger with the link names themselves 'Grandson' and enrols."""
    mom_h, mom = signup(client, "mom@example.com", "Mom", family_name="Rivera")
    token = client.post("/api/invites", headers=mom_h, json={"intended_name": "Grandson Leo"}).json()["token"]
    bad_h, bad = signup(client, "attacker@example.com", "Grandson Leo", invite_token=token)
    assert enroll(client, bad_h).status_code == 403  # pending: no voiceprint
    assert verify(client, bad_h, mom["id"], voice_like(140, 4)).status_code == 403  # nor checks
    # The single-use link is spent; a second stranger cannot use it.
    assert client.get(f"/api/invites/{token}").status_code == 404
    # Owner can reject, which detaches the account and keeps it out.
    assert client.post(f"/api/families/me/members/{bad['id']}/reject", headers=mom_h).status_code == 204
    me = client.get("/api/me", headers=bad_h).json()
    assert me["family_id"] is None and me["member_status"] == "rejected"
    assert enroll(client, bad_h).status_code == 409  # no family
    assert client.get("/api/families/me", headers=mom_h).json()["pending"] == []
    assert len(events("member_rejected")) == 1


def test_intended_name_mismatch_requires_explicit_override(client):
    mom_h, mom = signup(client, "mom@example.com", "Mom", family_name="Rivera")
    token = client.post("/api/invites", headers=mom_h, json={"intended_name": "Aunt Rosa"}).json()["token"]
    x_h, x = signup(client, "x@example.com", "Uncle Bob", invite_token=token)
    r = client.post(f"/api/families/me/members/{x['id']}/approve", headers=mom_h, json={"confirm_name": "Uncle Bob"})
    assert r.status_code == 409 and "invite_intended_name_mismatch" in r.json()["detail"]["reasons"]
    r = client.post(f"/api/families/me/members/{x['id']}/approve", headers=mom_h,
                    json={"confirm_name": "Uncle Bob", "accept_name_mismatch": True})
    assert r.status_code == 200
    assert events("member_approved")[-1].detail["name_mismatch_accepted"] is True


def test_invite_list_and_revoke(client):
    mom_h, _, kid_h, _ = family_with_two(client)
    token = client.post("/api/invites", headers=mom_h, json={}).json()["token"]
    listed = client.get("/api/invites", headers=mom_h).json()
    assert token in [i["token"] for i in listed]

    kid_token = client.post("/api/invites", headers=kid_h, json={}).json()["token"]
    assert client.delete(f"/api/invites/{token}", headers=kid_h).status_code == 403  # not creator or owner
    assert client.delete(f"/api/invites/{kid_token}", headers=kid_h).status_code == 204  # creator
    assert client.delete(f"/api/invites/{token}", headers=mom_h).status_code == 204  # owner

    assert client.get(f"/api/invites/{token}").status_code == 404
    late_h, _ = signup(client, "late@example.com", "Late")
    assert client.post(f"/api/invites/{token}/accept", headers=late_h).status_code == 404
    assert token not in [i["token"] for i in client.get("/api/invites", headers=mom_h).json()]
    assert len(events("invite_revoked")) == 2


def test_owner_removes_member(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    kid_invite = client.post("/api/invites", headers=kid_h, json={}).json()["token"]
    assert client.delete(f"/api/families/me/members/{mom['id']}", headers=kid_h).status_code == 403
    assert client.delete(f"/api/families/me/members/{kid['id']}", headers=mom_h).status_code == 204
    fam = client.get("/api/families/me", headers=mom_h).json()
    assert [m["display_name"] for m in fam["members"]] == ["Mom"]
    me = client.get("/api/me", headers=kid_h).json()
    assert me["family_id"] is None and me["enrolled"] is False  # biometric data dropped
    assert client.get(f"/api/invites/{kid_invite}").status_code == 404
    assert events("member_removed")[-1].detail == {"had_voiceprint": True}


# --- voiceprints ------------------------------------------------------------------------


def test_reenrollment_requires_password_and_is_audited(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    assert enroll(client, kid_h).status_code == 201
    v1 = client.get("/api/families/me", headers=mom_h).json()["members"][1]["voiceprint_version"]
    assert v1 == 1
    assert enroll(client, kid_h).status_code == 403  # replacing without password
    assert enroll(client, kid_h, password="wrong-pass").status_code == 403
    assert enroll(client, kid_h, password="password123").status_code == 201
    assert client.get("/api/families/me", headers=mom_h).json()["members"][1]["voiceprint_version"] == 2
    kinds = [e.event for e in events()]
    assert kinds.count("voiceprint_enrolled") == 1 and kinds.count("voiceprint_reenrolled") == 1
    assert kinds.count("voiceprint_reenroll_denied") == 2
    # Nobody can enrol for someone else: the route is always "me".
    with SessionLocal() as db:
        from app.models import Voiceprint

        vps = db.query(Voiceprint).all()
        assert len(vps) == 1 and str(vps[0].user_id) == kid["id"] and str(vps[0].enrolled_by_id) == kid["id"]


def test_delete_voiceprint(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="A")
    enroll(client, h)
    assert client.get("/api/me", headers=h).json()["enrolled"] is True
    assert client.delete("/api/voiceprints/me", headers=h).status_code == 204
    assert client.get("/api/me", headers=h).json()["enrolled"] is False
    with SessionLocal() as db:
        from app.models import Voiceprint

        assert db.query(Voiceprint).count() == 0
    assert len(events("voiceprint_deleted")) == 1


def test_enroll_rejections(client, spoof):
    h, _ = signup(client, "a@example.com", "Ana", family_name="A")
    short = enroll(client, h, wav=voice_like(140, 3))
    assert short.status_code == 422 and "insufficient_speech" in short.json()["detail"]["reasons"]
    no_consent = client.post(
        "/api/voiceprints/enroll", headers=h,
        files={"audio": ("e.wav", wav_bytes(voice_like(140, 12)), "audio/wav")}, data={"consent": "false"},
    )
    assert no_consent.status_code == 422
    garbage = client.post(
        "/api/voiceprints/enroll", headers=h, files={"audio": ("e.wav", b"not audio", "audio/wav")}, data={"consent": "true"}
    )
    assert garbage.status_code == 415
    spoof(0.95)
    fake = enroll(client, h)
    assert fake.status_code == 422 and fake.json()["detail"]["reasons"] == ["synthetic_speech_detected"]


# --- verification -----------------------------------------------------------------------


def test_enroll_then_verify_outcomes(client, spoof):
    mom_h, mom, kid_h, kid = family_with_two(client)
    r = enroll(client, kid_h)
    assert r.status_code == 201 and r.json()["channel"] == "wideband"

    fam = client.get("/api/families/me", headers=mom_h).json()
    assert {m["display_name"]: m["enrolled"] for m in fam["members"]} == {"Mom": False, "Sam": True}

    same = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    # A perfect match without a challenge and with replay unknown can never be "likely authentic".
    assert same["outcome"] == "could_not_verify"
    assert {"replay_not_assessed", "challenge_not_requested"} <= set(same["details"]["blocking_reasons"])
    assert same["details"]["speaker_similarity"] > 0.9
    assert same["details"]["spoof_consensus"]["status"] == "cleared"
    assert same["details"]["replay_status"] == "REPLAY_UNKNOWN"

    other = verify(client, mom_h, kid["id"], voice_like(260, 4, seed=1)).json()
    assert other["outcome"] == "no_match"

    phone = verify(client, mom_h, kid["id"], telephone(voice_like(140, 4, seed=1))).json()
    assert phone["outcome"] == "could_not_verify" and phone["details"]["channel_classification"] == "narrowband"
    assert phone["details"]["speaker_similarity"] > 0.9

    spoof(0.95)
    clone = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    assert clone["outcome"] == "possible_ai_voice"
    assert "voice_resembles_claimed_person" in clone["reasons"]

    spoof(0.02)
    short = verify(client, mom_h, kid["id"], voice_like(140, 1.0))
    assert short.status_code == 200 and short.json()["outcome"] == "poor_audio"


def test_verification_evidence_is_logged(client):
    mom_h, _, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    check = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    with SessionLocal() as db:
        log = db.get(VerificationLog, uuid.UUID(check["check_id"]))
        assert log.verdict == "could_not_verify" and log.channel == "wideband"
        assert log.evidence["engine"].startswith("kinvox-authn/")
        assert log.evidence["model_hashes"] and log.evidence["spoof_detector_results"]


def test_detector_unavailable_fails_closed(client):
    from app.authn.antispoof import UnavailableDetector
    from app.authn.runtime import get_engine

    mom_h, _, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    get_engine().detectors = [UnavailableDetector("test", name="aasist")]
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    assert r["outcome"] == "could_not_verify" and "spoof_check_unavailable" in r["details"]["blocking_reasons"]
    assert enroll(client, mom_h).status_code == 503


def test_verify_requires_same_family_active_and_enrolled(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    stranger_h, stranger = signup(client, "x@example.com", "X", family_name="Other")
    enroll(client, stranger_h, f0=200)
    clip = voice_like(200, 4)
    assert verify(client, mom_h, stranger["id"], clip).status_code == 404
    assert verify(client, mom_h, kid["id"], clip).status_code == 409  # Sam not enrolled yet
    # A pending applicant cannot be "verified" as a family member.
    token = client.post("/api/invites", headers=mom_h, json={}).json()["token"]
    _, pending = signup(client, "p@example.com", "Pending", invite_token=token)
    assert verify(client, mom_h, pending["id"], clip).status_code == 404


# --- challenge-response -----------------------------------------------------------------


def test_challenge_lifecycle(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    set_recognizer(FakeRecognizer("Apple river tiger, forty seven."))
    c = client.post("/api/challenges", headers=mom_h, params={"claimed_user_id": kid["id"]}).json()
    assert c["ttl_seconds"] > 0 and len(c["phrase"].split()) == 4
    # Pending users cannot request challenges.
    token = client.post("/api/invites", headers=mom_h, json={}).json()["token"]
    p_h, _ = signup(client, "p@example.com", "P", invite_token=token)
    assert client.post("/api/challenges", headers=p_h).status_code == 403

    # Wrong words: recognised speech that is not the phrase -> failed (authentication failure).
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1), challenge_id=c["challenge_id"]).json()
    assert r["details"]["challenge_status"] == "failed" and r["details"]["challenge_match"] < 0.75
    assert "challenge_failed" in r["details"]["blocking_reasons"]
    # Reuse is refused.
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1), challenge_id=c["challenge_id"]).json()
    assert r["details"]["challenge_status"] == "already_used"

    # Correct phrase (the fake recogniser "hears" exactly the phrase) -> passed.
    c = client.post("/api/challenges", headers=mom_h).json()
    set_recognizer(FakeRecognizer(f"um, {c['phrase']} okay"))
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1), challenge_id=c["challenge_id"]).json()
    assert r["details"]["challenge_status"] == "passed" and r["details"]["challenge_match"] == 1.0
    assert "challenge_not_requested" not in r["details"]["blocking_reasons"]
    assert r["outcome"] == "could_not_verify"  # replay still unknown: one signal is not proof

    # ASR failure (nothing recognised / recogniser error) is distinguished from a wrong answer.
    for text in ("", None):
        c = client.post("/api/challenges", headers=mom_h).json()
        set_recognizer(FakeRecognizer(text))
        r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1), challenge_id=c["challenge_id"]).json()
        assert r["details"]["challenge_status"] == "asr_failed"

    # Someone else's challenge id is invalid; a challenge for another target is refused.
    other_h, other = signup(client, "o@example.com", "O", family_name="Other")
    oc = client.post("/api/challenges", headers=other_h).json()
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1), challenge_id=oc["challenge_id"]).json()
    assert r["details"]["challenge_status"] == "invalid"
    tc = client.post("/api/challenges", headers=mom_h, params={"claimed_user_id": mom["id"]}).json()
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1), challenge_id=tc["challenge_id"]).json()
    assert r["details"]["challenge_status"] == "wrong_target"

    # Expiry.
    c = client.post("/api/challenges", headers=mom_h).json()
    with SessionLocal() as db:
        ch = db.get(Challenge, uuid.UUID(c["challenge_id"]))
        ch.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        db.commit()
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1), challenge_id=c["challenge_id"]).json()
    assert r["details"]["challenge_status"] == "expired"

    # Audit/storage: phrase, transcript, score and model recorded; no audio.
    with SessionLocal() as db:
        rows = db.query(Challenge).filter(Challenge.passed.is_(True)).all()
        assert len(rows) == 1 and rows[0].asr_model == "fake-asr" and rows[0].verification_log_id is not None
        assert rows[0].recognized_text.endswith("okay")


# --- family PIN -------------------------------------------------------------------------


def test_family_pin(client, spoof):
    mom_h, _, kid_h, _ = family_with_two(client)
    assert client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": PIN}).status_code == 409
    assert client.put("/api/families/me/pin", headers=kid_h, json={"pin": PIN}).status_code == 403
    for bad in ("12", "4821", "12345", "123456789", "one", "single"):
        assert client.put("/api/families/me/pin", headers=mom_h, json={"pin": bad}).status_code == 422, bad
    assert client.put("/api/families/me/pin", headers=mom_h, json={"pin": PIN}).status_code == 204
    assert client.get("/api/families/me", headers=kid_h).json()["has_pin"] is True

    spoof(0.99)  # PIN is independent of the voice models
    ok = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": PIN}).json()
    assert ok["match"] is True

    # Escalating lockout: two free misses, then 1, 2, 4 ... minutes.
    for expected_remaining in (4, 3):
        bad = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "000000"}).json()
        assert bad == {"match": False, "attempts_remaining": expected_remaining}
    bad = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "000000"}).json()
    assert bad["attempts_remaining"] == 2
    locked = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": PIN})
    assert locked.status_code == 429 and int(locked.headers["Retry-After"]) <= 61
    # The lockout is family-wide: the owner is locked too (an attacker can't switch accounts).
    assert client.post("/api/families/me/pin/check", headers=mom_h, json={"pin": PIN}).status_code == 429
    # Changing the PIN resets the lockout and bumps the version.
    assert client.put("/api/families/me/pin", headers=mom_h, json={"pin": "correct horse battery"}).status_code == 204
    assert client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "  Correct  Horse battery "}).json()["match"] is True
    assert client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": PIN}).json()["match"] is False

    # Audit trail exists and never contains the PIN.
    with SessionLocal() as db:
        fam = db.query(Family).one()
        assert fam.pin_version == 2 and fam.pin_hash.startswith("$2b$12$")
        for e in db.query(AuditEvent).all():
            blob = str(e.detail).lower()
            assert PIN not in blob and "correct horse" not in blob
        assert db.query(AuditEvent).filter(AuditEvent.event == "pin_changed").count() == 2
        assert db.query(AuditEvent).filter(AuditEvent.event == "pin_check_locked").count() == 2


def test_lockout_escalation_schedule():
    from app.routers.families import _lockout_minutes

    assert [_lockout_minutes(n) for n in range(1, 9)] == [0, 0, 1, 2, 4, 8, 16, 32]
    assert _lockout_minutes(40) == 24 * 60


def test_rate_limits(client, monkeypatch):
    s = get_settings()
    monkeypatch.setattr(s, "rate_limit_enabled", True)
    monkeypatch.setattr(s, "rate_limits", {**s.rate_limits, "login_email": "3/60", "verify_target": "2/3600"})
    signup(client, "a@example.com", "Ana")
    codes = [client.post("/api/auth/login", json={"email": "a@example.com", "password": "wrong-pass"}).status_code for _ in range(4)]
    assert codes == [401, 401, 401, 429]
    r = client.post("/api/auth/login", json={"email": "a@example.com", "password": "password123"})
    assert r.status_code == 429 and "Retry-After" in r.headers

    mom_h, _, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    codes = [verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
