"""Challenge protocol v2: typed multi-step sessions (Quick / Strong Check)."""

import uuid
from datetime import datetime, timedelta, timezone

from app.authn.challenge import FakeRecognizer
from app.authn.protocol import (
    KIND_NUMBERS, KIND_PHRASE, KIND_REVERSE, KIND_SUM, MODE_QUICK, MODE_STRONG, ChallengeProtocol, Observation, Verifier)
from app.authn.runtime import set_recognizer
from app.db import SessionLocal
from app.models import Challenge, ChallengeSession

from .conftest import signup, voice_like
from .test_api import enroll, family_with_two, verify

NOW = datetime(2026, 9, 24, 12, 0, tzinfo=timezone.utc)


# ------------------------------------------------------------------ unit


def test_generate_modes_and_steps():
    q = ChallengeProtocol.generate(MODE_QUICK)
    assert [s.kind for s in q.steps] == [KIND_PHRASE] and q.bits > 30
    s = ChallengeProtocol.generate(MODE_STRONG)
    assert [x.kind for x in s.steps] == [KIND_PHRASE, KIND_REVERSE, KIND_NUMBERS, KIND_SUM]
    assert s.bits > 65
    phrase, rev, nums, tot = s.steps
    assert len(phrase.expected.split()) == 4 and phrase.expected.split()[-1].isdigit()
    a, b = rev.prompt.split('"')[1].split()
    assert rev.expected == f"{b} {a}" and rev.min_fraction == 1.0
    assert all(t.isdigit() and 10 <= int(t) <= 99 for t in nums.expected.split()) and len(set(nums.expected.split())) == 3
    x, y = [int(t) for t in tot.prompt.replace("?", "").split() if t.isdigit()]
    assert tot.expected == str(x + y)
    # round trip through JSON
    assert ChallengeProtocol.from_dict(s.to_dict()).to_dict() == s.to_dict()
    # spoken hints spell numbers (what a TTS relay would produce)
    assert not any(ch.isdigit() for ch in nums.spoken_hint)
    for _ in range(50):
        p = ChallengeProtocol.generate(MODE_STRONG)
        assert len(set(p.steps[1].expected.split())) == 2


def test_step_status_uses_the_step_fraction():
    s = ChallengeProtocol.generate(MODE_STRONG)
    phrase, rev, nums, tot = s.steps
    assert Verifier.step_status(phrase, 0.75, "passed") == "passed"
    assert Verifier.step_status(phrase, 0.5, "failed") == "failed"
    assert Verifier.step_status(rev, 0.5, "failed") == "failed"       # order matters: 1 of 2 in order
    assert Verifier.step_status(nums, 2 / 3, "failed") == "failed"
    assert Verifier.step_status(nums, 1.0, "passed") == "passed"
    assert Verifier.step_status(tot, None, "asr_failed") == "asr_failed"
    assert Verifier.step_status(tot, 0.0, "unavailable") == "unavailable"
    # reverse: right words in the wrong order -> failed
    a, b = rev.expected.split()
    assert Verifier.score_step(rev, f"{b} {a}")[0] < 1.0
    # ...even when the wrong order is said twice (the loose matcher would find a-then-b across repeats)
    assert Verifier.score_step(rev, f"okay, {b} {a}. {b} {a}. done")[0] < 1.0
    assert Verifier.score_step(rev, f"{b}, no wait, {a} {b}")[0] < 1.0  # answered once: a correction does not count
    assert Verifier.score_step(rev, f"sure: {a} {b}, {a} {b}")[0] == 1.0
    # numbers: Whisper often glues spoken numbers together; the exact concatenation counts, a wrong order does not
    n1, n2, n3 = nums.expected.split()
    assert Verifier.score_step(nums, f"okay {n1}{n2}{n3} is that all")[0] == 1.0
    assert Verifier.score_step(nums, f"{n3}{n2}{n1}")[0] < 1.0 or n1 == n3
    assert Verifier.score_step(nums, f"{n1}, {n2}, {n3}.")[0] == 1.0
    assert Verifier.score_step(nums, f"{n1} {n3} {n2}")[0] < 1.0
    # partial and unexpected answers: a partial phrase can pass (3 of 4 tokens), a partial exact step cannot,
    # and an unrelated answer fails every kind
    w = phrase.expected.split()
    assert Verifier.step_status(phrase, *[Verifier.score_step(phrase, " ".join(w[:3]))[0], "passed"]) == "passed"
    assert Verifier.step_status(nums, Verifier.score_step(nums, nums.expected.split()[0])[0], "failed") == "failed"
    for st in (phrase, rev, nums, tot):
        assert Verifier.score_step(st, "sorry what do you want me to say again")[0] < st.min_fraction
    # sum: exact single token
    assert Verifier.score_step(tot, f"it is {tot.expected}")[0] == 1.0 and Verifier.score_step(tot, "seventeen hundred")[0] < 1.0 or tot.expected == "17"


def _obs(i, status, latency=3.0, outcome="could_not_verify"):
    return Observation(step_index=i, status=status, issued_at=NOW, received_at=NOW + timedelta(seconds=latency),
                       engine_outcome=outcome)


def test_evaluate_protocol():
    p = ChallengeProtocol.generate(MODE_STRONG)
    r = Verifier.evaluate(p, [])
    assert r.status == "open" and r.next_step == 0 and r.steps_total == 4
    r = Verifier.evaluate(p, [_obs(0, "passed"), _obs(1, "passed")])
    assert r.status == "open" and r.next_step == 2 and r.steps_passed == 2 and r.latency_seconds == [3.0, 3.0, None, None]
    r = Verifier.evaluate(p, [_obs(i, "passed") for i in range(4)])
    assert r.status == "passed" and r.next_step is None and r.worst_engine_outcome == "could_not_verify"
    r = Verifier.evaluate(p, [_obs(0, "passed"), _obs(1, "failed")])
    assert r.status == "failed" and "not answered correctly" in r.reasons[0]
    r = Verifier.evaluate(p, [_obs(i, "passed") for i in range(3)] + [_obs(3, "asr_failed")])
    assert r.status == "open" and r.next_step == 3 and r.steps_inconclusive == 1  # asked again
    r = Verifier.evaluate(p, [_obs(0, "passed"), _obs(1, "expired")])
    assert r.status == "expired"
    r = Verifier.evaluate(p, [_obs(0, "passed")], expired=True)
    assert r.status == "expired"
    r = Verifier.evaluate(p, [_obs(i, "passed", outcome=o) for i, o in enumerate(["could_not_verify", "no_match", "could_not_verify", "could_not_verify"])])
    assert r.status == "passed" and r.worst_engine_outcome == "no_match" and "no_match" in r.reasons[0]
    # observations survive JSON
    o = _obs(2, "passed")
    assert Observation.from_dict(o.to_dict()).to_dict() == o.to_dict()


# ------------------------------------------------------------------ API


def _step(sess):
    return next(s for s in sess["steps"] if s["challenge_id"])


def _age_session(sid):
    with SessionLocal() as db:
        s = db.get(ChallengeSession, uuid.UUID(sid))
        s.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
        for c in db.query(Challenge).filter(Challenge.session_id == s.id):
            c.expires_at = s.expires_at
        db.commit()


def test_strong_check_passes_when_every_step_is_answered(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    r = client.post("/api/challenge-sessions", headers=mom_h, json={"claimed_user_id": kid["id"], "mode": "strong"})
    assert r.status_code == 201, r.text
    sess = r.json()
    assert sess["status"] == "open" and sess["mode"] == "strong" and len(sess["steps"]) == 4
    assert [s["status"] for s in sess["steps"]] == ["pending", "not_issued", "not_issued", "not_issued"]
    assert sess["steps"][1]["prompt"] is None  # later prompts are not revealed early
    with SessionLocal() as db:
        proto = db.get(ChallengeSession, uuid.UUID(sess["session_id"])).protocol
    for i in range(4):
        st = _step(sess)
        assert st["index"] == i and st["prompt"]
        # next step cannot be issued while the current one awaits an answer
        assert client.post(f"/api/challenge-sessions/{sess['session_id']}/next", headers=mom_h).status_code == 409
        set_recognizer(FakeRecognizer(f"uh, {proto['steps'][i]['expected']}."))
        v = verify(client, mom_h, kid["id"], voice_like(140, 4, seed=i), challenge_id=st["challenge_id"]).json()
        assert v["details"]["challenge_status"] == "passed"
        assert v["details"]["challenge_session"]["step"] == i and v["details"]["challenge_session"]["step_status"] == "passed"
        sess = client.get(f"/api/challenge-sessions/{sess['session_id']}", headers=mom_h).json()
        assert sess["steps"][i]["status"] == "passed" and sess["steps"][i]["latency_seconds"] is not None
        assert sess["steps"][i]["engine_outcome"] == "could_not_verify" and sess["steps"][i]["verification_log_id"]
        if i < 3:
            assert sess["status"] == "open" and sess["result"]["next_step"] == i + 1
            sess = client.post(f"/api/challenge-sessions/{sess['session_id']}/next", headers=mom_h).json()
            assert sess["current_step"] == i + 1 and _step(sess)["index"] == i + 1
    assert sess["status"] == "passed" and sess["result"]["steps_passed"] == 4 and sess["result"]["worst_engine_outcome"] == "could_not_verify"
    assert client.post(f"/api/challenge-sessions/{sess['session_id']}/next", headers=mom_h).status_code == 409
    # the step challenges are ordinary single-use challenges: replaying one is refused
    v = verify(client, mom_h, kid["id"], voice_like(140, 4), challenge_id=sess["steps"][3]["verification_log_id"] and _first_challenge_id(sess)).json()
    assert v["details"]["challenge_status"] == "already_used"
    # a stranger cannot read the session
    o_h, _ = signup(client, "o@example.com", "O", family_name="Other")
    assert client.get(f"/api/challenge-sessions/{sess['session_id']}", headers=o_h).status_code == 404


def _first_challenge_id(sess):
    with SessionLocal() as db:
        return str(db.query(Challenge).filter(Challenge.session_id == uuid.UUID(sess["session_id"]), Challenge.step_index == 0).one().id)


def test_strong_check_fails_on_one_wrong_step_and_is_closed(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    sess = client.post("/api/challenge-sessions", headers=mom_h, json={"claimed_user_id": kid["id"], "mode": "strong"}).json()
    with SessionLocal() as db:
        proto = db.get(ChallengeSession, uuid.UUID(sess["session_id"])).protocol
    set_recognizer(FakeRecognizer(proto["steps"][0]["expected"]))
    verify(client, mom_h, kid["id"], voice_like(140, 4), challenge_id=_step(sess)["challenge_id"])
    sess = client.post(f"/api/challenge-sessions/{sess['session_id']}/next", headers=mom_h).json()
    # reverse step answered in the original (wrong) order
    b, a = proto["steps"][1]["expected"].split()
    set_recognizer(FakeRecognizer(f"{a} {b}"))
    v = verify(client, mom_h, kid["id"], voice_like(140, 4), challenge_id=_step(sess)["challenge_id"]).json()
    assert v["details"]["challenge_status"] == "failed" and v["details"]["challenge_match"] < 1.0
    sess = client.get(f"/api/challenge-sessions/{sess['session_id']}", headers=mom_h).json()
    assert sess["status"] == "failed" and sess["steps"][1]["status"] == "failed" and sess["steps"][1]["transcript"] == f"{a} {b}"
    assert sess["result"]["steps_failed"] == 1 and sess["result"]["next_step"] == 2
    r = client.post(f"/api/challenge-sessions/{sess['session_id']}/next", headers=mom_h)
    assert r.status_code == 409 and "failed" in r.text


def test_step_reissued_only_when_recognition_failed(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    sess = client.post("/api/challenge-sessions", headers=mom_h, json={"claimed_user_id": kid["id"], "mode": "strong"}).json()
    set_recognizer(FakeRecognizer(""))  # nothing heard
    v = verify(client, mom_h, kid["id"], voice_like(140, 4), challenge_id=_step(sess)["challenge_id"]).json()
    assert v["details"]["challenge_status"] == "asr_failed"
    sess = client.get(f"/api/challenge-sessions/{sess['session_id']}", headers=mom_h).json()
    assert sess["status"] == "open" and sess["steps"][0]["status"] == "asr_failed"
    sess = client.post(f"/api/challenge-sessions/{sess['session_id']}/next", headers=mom_h).json()
    assert _step(sess)["index"] == 0 and sess["current_step"] == 0  # same step, new challenge, new prompt text allowed
    with SessionLocal() as db:
        assert db.query(Challenge).filter(Challenge.session_id == uuid.UUID(sess["session_id"])).count() == 2


def test_quick_check_is_one_step_and_sessions_expire(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    sess = client.post("/api/challenge-sessions", headers=mom_h, json={"claimed_user_id": kid["id"]}).json()
    assert sess["mode"] == "quick" and len(sess["steps"]) == 1
    with SessionLocal() as db:
        proto = db.get(ChallengeSession, uuid.UUID(sess["session_id"])).protocol
    set_recognizer(FakeRecognizer(proto["steps"][0]["expected"]))
    verify(client, mom_h, kid["id"], voice_like(140, 4), challenge_id=_step(sess)["challenge_id"])
    sess = client.get(f"/api/challenge-sessions/{sess['session_id']}", headers=mom_h).json()
    assert sess["status"] == "passed" and sess["result"]["bits"] > 30

    sess = client.post("/api/challenge-sessions", headers=mom_h, json={"claimed_user_id": kid["id"], "mode": "strong"}).json()
    _age_session(sess["session_id"])
    sess = client.get(f"/api/challenge-sessions/{sess['session_id']}", headers=mom_h).json()
    assert sess["status"] == "expired" and sess["steps"][0]["status"] == "expired"
    assert client.post(f"/api/challenge-sessions/{sess['session_id']}/next", headers=mom_h).status_code == 409
    # bad mode / wrong family
    assert client.post("/api/challenge-sessions", headers=mom_h, json={"claimed_user_id": kid["id"], "mode": "ultra"}).status_code == 422
    o_h, other = signup(client, "o@example.com", "O", family_name="Other")
    assert client.post("/api/challenge-sessions", headers=mom_h, json={"claimed_user_id": other["id"]}).status_code == 404


def test_step_challenge_bound_to_claimed_member(client):
    mom_h, mom, kid_h, kid = family_with_two(client)
    enroll(client, kid_h)
    enroll(client, mom_h, f0=200)
    sess = client.post("/api/challenge-sessions", headers=kid_h, json={"claimed_user_id": mom["id"], "mode": "quick"}).json()
    set_recognizer(FakeRecognizer("anything"))
    # kid tries to spend mom's step on a check of... mom, from kid's account: allowed; on kid: wrong target
    sess2 = client.post("/api/challenge-sessions", headers=mom_h, json={"claimed_user_id": kid["id"], "mode": "quick"}).json()
    v = verify(client, mom_h, mom["id"], voice_like(200, 4), challenge_id=_step(sess2)["challenge_id"])
    assert v.status_code == 200 and v.json()["details"]["challenge_status"] == "wrong_target"
    s2 = client.get(f"/api/challenge-sessions/{sess2['session_id']}", headers=mom_h).json()
    assert s2["status"] == "open" and s2["steps"][0]["status"] == "unavailable" and s2["result"]["next_step"] == 0
    s2 = client.post(f"/api/challenge-sessions/{sess2['session_id']}/next", headers=mom_h).json()  # the step is asked again
    assert _step(s2)["index"] == 0 and _step(s2)["challenge_id"] != _step(sess2)["challenge_id"]
