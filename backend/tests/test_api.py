from app.authn.channel import telephone
from app.config import get_settings

from .conftest import signup, voice_like, wav_bytes


def family_with_two(client):
    """Owner creates family, second member joins through an invite link."""
    mom_h, mom = signup(client, "mom@example.com", "Mom", family_name="Rivera")
    invite = client.post("/api/invites", headers=mom_h).json()
    assert invite["url"].endswith(f"/join/{invite['token']}")
    kid_h, kid = signup(client, "kid@example.com", "Sam", invite_token=invite["token"])
    assert kid["family_id"] == mom["family_id"]
    return mom_h, mom, kid_h, kid


def enroll(client, headers, f0=140, wav=None):
    return client.post(
        "/api/voiceprints/enroll",
        headers=headers,
        files={"audio": ("e.wav", wav_bytes(voice_like(f0, 12) if wav is None else wav), "audio/wav")},
        data={"consent": "true"},
    )


def verify(client, headers, claimed_id, wav):
    return client.post(
        "/api/verify", headers=headers, data={"claimed_user_id": claimed_id}, files={"audio": ("c.wav", wav_bytes(wav), "audio/wav")}
    )


def test_signup_login_me(client):
    h, user = signup(client, "a@example.com", "Ana")
    assert user["family_id"] is None
    assert client.get("/api/me", headers=h).json()["email"] == "a@example.com"
    r = client.post("/api/auth/login", json={"email": "A@example.com", "password": "password123"})
    assert r.status_code == 200
    assert client.post("/api/auth/login", json={"email": "a@example.com", "password": "nope-nope"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "nobody@example.com", "password": "nope-nope"}).status_code == 401
    assert client.get("/api/me").status_code == 401


def test_invite_preview_and_accept_existing_user(client):
    mom_h, *_ = signup(client, "mom@example.com", "Mom", family_name="Rivera")
    token = client.post("/api/invites", headers=mom_h).json()["token"]

    preview = client.get(f"/api/invites/{token}").json()
    assert preview == {"family_name": "Rivera", "invited_by": "Mom", "member_count": 1}

    dad_h, _ = signup(client, "dad@example.com", "Dad")
    r = client.post(f"/api/invites/{token}/accept", headers=dad_h)
    assert r.status_code == 200
    fam = client.get("/api/families/me", headers=dad_h).json()
    assert [m["display_name"] for m in fam["members"]] == ["Mom", "Dad"]
    assert client.get("/api/invites/bogus").status_code == 404


def test_invite_list_and_revoke(client):
    mom_h, _, kid_h, _ = family_with_two(client)
    token = client.post("/api/invites", headers=mom_h).json()["token"]
    listed = client.get("/api/invites", headers=mom_h).json()
    assert token in [i["token"] for i in listed]

    kid_token = client.post("/api/invites", headers=kid_h).json()["token"]
    assert client.delete(f"/api/invites/{token}", headers=kid_h).status_code == 403  # not creator or owner
    assert client.delete(f"/api/invites/{kid_token}", headers=kid_h).status_code == 204  # creator
    assert client.delete(f"/api/invites/{token}", headers=mom_h).status_code == 204  # owner

    assert client.get(f"/api/invites/{token}").status_code == 404
    late_h, _ = signup(client, "late@example.com", "Late")
    assert client.post(f"/api/invites/{token}/accept", headers=late_h).status_code == 404
    assert token not in [i["token"] for i in client.get("/api/invites", headers=mom_h).json()]


def test_owner_removes_member(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    kid_invite = client.post("/api/invites", headers=kid_h).json()["token"]
    assert client.delete(f"/api/families/me/members/{mom['id']}", headers=kid_h).status_code == 403
    assert client.delete(f"/api/families/me/members/{kid['id']}", headers=mom_h).status_code == 204
    fam = client.get("/api/families/me", headers=mom_h).json()
    assert [m["display_name"] for m in fam["members"]] == ["Mom"]
    me = client.get("/api/me", headers=kid_h).json()
    assert me["family_id"] is None and me["enrolled"] is False  # biometric data dropped
    assert client.get(f"/api/invites/{kid_invite}").status_code == 404


def test_enroll_then_verify_outcomes(client, spoof):
    mom_h, mom, kid_h, kid = family_with_two(client)
    r = enroll(client, kid_h)
    assert r.status_code == 201 and r.json()["channel"] == "wideband"

    fam = client.get("/api/families/me", headers=mom_h).json()
    assert {m["display_name"]: m["enrolled"] for m in fam["members"]} == {"Mom": False, "Sam": True}

    same = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    assert same["outcome"] == "likely_authentic" and same["authentication_confidence"] == "moderate"
    assert "replay_not_assessed" in same["reasons"]
    assert same["details"]["speaker"]["similarity"] > 0.9

    other = verify(client, mom_h, kid["id"], voice_like(260, 4, seed=1)).json()
    assert other["outcome"] == "no_match"

    phone = verify(client, mom_h, kid["id"], telephone(voice_like(140, 4, seed=1))).json()
    assert phone["outcome"] == "likely_authentic" and phone["details"]["channel_classification"] == "narrowband"

    spoof(0.95)
    clone = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    assert clone["outcome"] == "possible_ai_voice"
    assert "voice_resembles_claimed_person" in clone["reasons"]

    spoof(0.02)
    short = verify(client, mom_h, kid["id"], voice_like(140, 1.0))
    assert short.status_code == 200 and short.json()["outcome"] == "poor_audio"


def test_verification_evidence_is_logged(client):
    from app.db import SessionLocal
    from app.models import VerificationLog

    mom_h, _, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    check = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    with SessionLocal() as db:
        log = db.get(VerificationLog, __import__("uuid").UUID(check["check_id"]))
        assert log.verdict == "likely_authentic" and log.channel == "wideband"
        assert log.evidence["models"]["engine"].startswith("kinvox-authn/")
        assert log.spoof_score is not None and log.score > 0.9


def test_detector_unavailable_fails_closed(client):
    from app.authn.antispoof import UnavailableDetector
    from app.authn.runtime import get_engine

    mom_h, _, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    get_engine().detector = UnavailableDetector("test")
    r = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=1)).json()
    assert r["outcome"] == "could_not_verify" and "spoof_check_unavailable" in r["reasons"]
    assert enroll(client, mom_h).status_code == 503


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


def test_verify_requires_same_family_and_enrollment(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    stranger_h, stranger = signup(client, "x@example.com", "X", family_name="Other")
    enroll(client, stranger_h, f0=200)
    clip = voice_like(200, 4)
    assert verify(client, mom_h, stranger["id"], clip).status_code == 404
    assert verify(client, mom_h, kid["id"], clip).status_code == 409  # Sam not enrolled yet


def test_delete_voiceprint(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="A")
    enroll(client, h)
    assert client.get("/api/me", headers=h).json()["enrolled"] is True
    assert client.delete("/api/voiceprints/me", headers=h).status_code == 204
    assert client.get("/api/me", headers=h).json()["enrolled"] is False


def test_family_pin(client, spoof):
    mom_h, _, kid_h, _ = family_with_two(client)
    assert client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "1234"}).status_code == 409
    assert client.put("/api/families/me/pin", headers=kid_h, json={"pin": "4821"}).status_code == 403
    assert client.put("/api/families/me/pin", headers=mom_h, json={"pin": "12"}).status_code == 422
    assert client.put("/api/families/me/pin", headers=mom_h, json={"pin": "4821"}).status_code == 204
    assert client.get("/api/families/me", headers=kid_h).json()["has_pin"] is True

    spoof(0.99)  # PIN is independent of the voice models
    ok = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "4821"}).json()
    assert ok["match"] is True

    for expected_remaining in (4, 3, 2, 1, 0):
        bad = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "0000"}).json()
        assert bad == {"match": False, "attempts_remaining": expected_remaining}
    locked = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "4821"})
    assert locked.status_code == 429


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
