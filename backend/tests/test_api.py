from .conftest import signup, tone_wav


def family_with_two(client):
    """Owner creates family, second member joins through an invite link."""
    mom_h, mom = signup(client, "mom@example.com", "Mom", family_name="Rivera")
    invite = client.post("/api/invites", headers=mom_h).json()
    assert invite["url"].endswith(f"/join/{invite['token']}")
    kid_h, kid = signup(client, "kid@example.com", "Sam", invite_token=invite["token"])
    assert kid["family_id"] == mom["family_id"]
    return mom_h, mom, kid_h, kid


def enroll(client, headers, freq):
    return client.post(
        "/api/voiceprints/enroll",
        headers=headers,
        files={"audio": ("e.wav", tone_wav(freq, 12), "audio/wav")},
        data={"consent": "true"},
    )


def test_signup_login_me(client):
    h, user = signup(client, "a@example.com", "Ana")
    assert user["family_id"] is None
    assert client.get("/api/me", headers=h).json()["email"] == "a@example.com"
    r = client.post("/api/auth/login", json={"email": "A@example.com", "password": "password123"})
    assert r.status_code == 200
    assert client.post("/api/auth/login", json={"email": "a@example.com", "password": "nope-nope"}).status_code == 401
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


def test_enroll_then_verify_match_and_mismatch(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    assert enroll(client, kid_h, 220).status_code == 201

    fam = client.get("/api/families/me", headers=mom_h).json()
    assert {m["display_name"]: m["enrolled"] for m in fam["members"]} == {"Mom": False, "Sam": True}

    def verify(freq):
        return client.post(
            "/api/verify",
            headers=mom_h,
            data={"claimed_user_id": kid["id"]},
            files={"audio": ("c.wav", tone_wav(freq, 4), "audio/wav")},
        ).json()

    same = verify(220)
    assert same["verdict"] == "verified" and same["score"] > 0.9
    other = verify(600)
    assert other["verdict"] == "flagged" and other["score"] < same["score"]


def test_enroll_rejects_short_audio_and_missing_consent(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="A")
    short = client.post(
        "/api/voiceprints/enroll",
        headers=h,
        files={"audio": ("e.wav", tone_wav(200, 3), "audio/wav")},
        data={"consent": "true"},
    )
    assert short.status_code == 422
    no_consent = client.post(
        "/api/voiceprints/enroll",
        headers=h,
        files={"audio": ("e.wav", tone_wav(200, 12), "audio/wav")},
        data={"consent": "false"},
    )
    assert no_consent.status_code == 422
    garbage = client.post(
        "/api/voiceprints/enroll",
        headers=h,
        files={"audio": ("e.wav", b"not audio", "audio/wav")},
        data={"consent": "true"},
    )
    assert garbage.status_code == 415


def test_verify_requires_same_family_and_enrollment(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    stranger_h, stranger = signup(client, "x@example.com", "X", family_name="Other")
    enroll(client, stranger_h, 300)
    clip = {"audio": ("c.wav", tone_wav(300, 4), "audio/wav")}

    r = client.post("/api/verify", headers=mom_h, data={"claimed_user_id": stranger["id"]}, files=clip)
    assert r.status_code == 404
    r = client.post("/api/verify", headers=mom_h, data={"claimed_user_id": kid["id"]}, files=clip)
    assert r.status_code == 409  # Sam not enrolled yet


def test_delete_voiceprint(client):
    h, _ = signup(client, "a@example.com", "Ana", family_name="A")
    enroll(client, h, 200)
    assert client.get("/api/me", headers=h).json()["enrolled"] is True
    assert client.delete("/api/voiceprints/me", headers=h).status_code == 204
    assert client.get("/api/me", headers=h).json()["enrolled"] is False


def test_family_pin(client):
    mom_h, _, kid_h, _ = family_with_two(client)
    assert client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "1234"}).status_code == 409
    assert client.put("/api/families/me/pin", headers=kid_h, json={"pin": "4821"}).status_code == 403
    assert client.put("/api/families/me/pin", headers=mom_h, json={"pin": "12"}).status_code == 422
    assert client.put("/api/families/me/pin", headers=mom_h, json={"pin": "4821"}).status_code == 204
    assert client.get("/api/families/me", headers=kid_h).json()["has_pin"] is True

    ok = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "4821"}).json()
    assert ok["match"] is True

    for expected_remaining in (4, 3, 2, 1, 0):
        bad = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "0000"}).json()
        assert bad == {"match": False, "attempts_remaining": expected_remaining}
    locked = client.post("/api/families/me/pin/check", headers=kid_h, json={"pin": "4821"})
    assert locked.status_code == 429
