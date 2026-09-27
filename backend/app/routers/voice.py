import uuid

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from ..audio import AudioError, decode_audio
from datetime import datetime, timedelta, timezone

from ..authn.challenge import check_response, new_phrase
from ..authn.protocol import (PROTO_OPEN, PROTO_EXPIRED, STEP_EXPIRED, ChallengeProtocol, Observation, Verifier)
from ..authn.engine import ChallengeInput, VoiceprintRef
from ..authn.evidence import CHALLENGE_EXPIRED, CHALLENGE_NOT_REQUESTED, CHALLENGE_USED
from ..authn.runtime import get_engine, get_recognizer
from ..config import get_settings
from ..db import get_db
from ..audit import audit
from ..models import MEMBER_ACTIVE, Challenge, ChallengeSession, User, VerificationLog, Voiceprint, utcnow
from ..ratelimit import enforce
from ..schemas import ChallengeOut, ChallengeSessionOut, ConsentPhraseOut, EnrollOut, SessionCreateIn, SessionStepOut, VerifyOut
from ..security import check_secret, get_current_user, require_family
from ..voiceprints import load as load_embeddings, store as store_embeddings

router = APIRouter(prefix="/api", tags=["voice"])

ENROLL_MAX_SECONDS = 30.0
VERIFY_MAX_SECONDS = 120.0

ENROLL_MESSAGES = {
    "insufficient_speech": "We didn't hear enough speech. Read the whole phrase at a normal pace.",
    "very_noisy": "There's too much background noise. Find a quiet room and try again.",
    "noisy": "There's some background noise. A quieter room will give you a better voiceprint.",
    "heavy_clipping": "Your voice is distorting. Hold the phone a little further away.",
    "clipping": "Your voice is distorting slightly. Hold the phone a little further away.",
    "snr_unmeasurable": "We couldn't analyse that recording. Please try again.",
    "channel_unknown": "We couldn't analyse that recording. Please try again.",
    "synthetic_speech_detected": "This recording sounds computer-generated. Please record your own voice live.",
}


def consent_phrase(name: str) -> str:
    return (
        f"My name is {name}. I am recording my voice for Kinvox so my family can check that it is "
        "really me when I call. I agree to Kinvox storing a voiceprint made from this recording, "
        "and I know I can delete it at any time. The quick brown fox jumps over the lazy dog, "
        "and my family will always know my real voice."
    )


async def _read_audio(audio: UploadFile, max_seconds: float) -> tuple[np.ndarray, int]:
    settings = get_settings()
    data = await audio.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Audio file is too large.")
    try:
        wav, sr = decode_audio(data)
    except AudioError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc))
    if len(wav) / sr > max_seconds:
        raise HTTPException(422, f"Clip is too long; keep it under {int(max_seconds)} seconds.")
    return wav, sr


@router.get("/voiceprints/consent-phrase", response_model=ConsentPhraseOut)
def get_consent_phrase(user: User = Depends(get_current_user)) -> ConsentPhraseOut:
    return ConsentPhraseOut(phrase=consent_phrase(user.display_name), min_seconds=10, max_seconds=15)


@router.post("/voiceprints/enroll", response_model=EnrollOut, status_code=201)
async def enroll(
    request: Request,
    audio: UploadFile = File(...),
    consent: bool = Form(...),
    password: str | None = Form(None),
    user: User = Depends(require_family),
    db: Session = Depends(get_db),
) -> EnrollOut:
    """Create (or, with the account password, replace) the caller's *own* voiceprint.

    Only an active member may enrol, and only for themselves: the voiceprint row is
    keyed by the authenticated user, so nobody can enrol under another identity.
    """
    if not consent:
        raise HTTPException(422, "Consent is required to enroll a voiceprint.")
    enforce("enroll_user", str(user.id))
    replacing = user.voiceprint is not None
    if replacing:
        # Re-enrollment needs fresh authentication: a stolen session must not be enough.
        if not password or not check_secret(password, user.password_hash):
            audit(db, "voiceprint_reenroll_denied", family_id=user.family_id, actor_id=user.id, subject_id=user.id,
                  detail={"reason": "password_required"}, request=request)
            db.commit()
            raise HTTPException(status.HTTP_403_FORBIDDEN, "Enter your password to replace your voiceprint.")
    wav, sr = await _read_audio(audio, ENROLL_MAX_SECONDS)
    engine = get_engine()
    result = await run_in_threadpool(engine.enroll, wav, sr)

    if not result.accepted:
        if "spoof_check_unavailable" in result.reasons:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "Voice security check is unavailable. Try again later.")
        first = next((r for r in result.reasons if r in ENROLL_MESSAGES), None)
        raise HTTPException(
            422,
            {"message": ENROLL_MESSAGES.get(first, "We couldn't use that recording. Please try again."), "reasons": result.reasons},
        )

    vp = user.voiceprint or Voiceprint(user_id=user.id, version=0)
    vp.version = (vp.version or 0) + 1
    vp.enrolled_by_id = user.id
    if vp.user_id is None:
        vp.user_id = user.id
    store_embeddings(vp, result.wideband, result.narrowband)
    vp.enroll_channel = result.evidence.get("enrolled_channel")
    vp.enroll_evidence = result.evidence
    vp.model = engine.speaker.name
    vp.speech_seconds = result.speech_seconds
    vp.consent_phrase = consent_phrase(user.display_name)
    vp.consented_at = vp.created_at = utcnow()
    db.add(vp)
    audit(db, "voiceprint_reenrolled" if replacing else "voiceprint_enrolled", family_id=user.family_id, actor_id=user.id,
          subject_id=user.id, detail={"version": vp.version, "channel": vp.enroll_channel,
                                      "speech_s": round(result.speech_seconds, 1)}, request=request)
    db.commit()
    return EnrollOut(enrolled_at=vp.created_at, speech_seconds=result.speech_seconds, model=vp.model, channel=vp.enroll_channel or "unknown")


@router.delete("/voiceprints/me", status_code=204)
def delete_voiceprint(request: Request, user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> None:
    if user.voiceprint is not None:
        db.delete(user.voiceprint)
        audit(db, "voiceprint_deleted", family_id=user.family_id, actor_id=user.id, subject_id=user.id, request=request)
        db.commit()


def _aware(dt: datetime) -> datetime:
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@router.post("/challenges", response_model=ChallengeOut, status_code=201)
def create_challenge(
    claimed_user_id: uuid.UUID | None = None, user: User = Depends(require_family), db: Session = Depends(get_db)
) -> ChallengeOut:
    """Issue a fresh one-time phrase. Server-generated, short-lived, single use."""
    enforce("challenge_user", str(user.id))
    ttl = get_settings().challenge_ttl_seconds
    c = Challenge(
        issued_to_id=user.id,
        claimed_user_id=claimed_user_id,
        phrase=new_phrase(),
        expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl),
    )
    db.add(c)
    db.commit()
    return ChallengeOut(challenge_id=c.id, phrase=c.phrase, expires_at=c.expires_at, ttl_seconds=ttl)


# --- challenge protocol v2: Quick / Strong Check sessions ---------------------------------------


def _issue_step(db: Session, sess: ChallengeSession, index: int) -> Challenge:
    proto = ChallengeProtocol.from_dict(sess.protocol)
    step = proto.steps[index]
    c = Challenge(issued_to_id=sess.issued_to_id, claimed_user_id=sess.claimed_user_id, phrase=step.expected,
                  expires_at=sess.expires_at, session_id=sess.id, step_index=index, kind=step.kind)
    db.add(c)
    db.flush()
    obs = [Observation.from_dict(o) for o in sess.observations]
    obs = [o for o in obs if o.step_index != index]
    obs.append(Observation(step_index=index, status="pending", issued_at=datetime.now(timezone.utc), challenge_id=str(c.id)))
    sess.observations = [o.to_dict() for o in sorted(obs, key=lambda o: o.step_index)]
    sess.current_step = index
    return c


def _refresh_session(sess: ChallengeSession) -> None:
    """Recompute status/result from observations; expire if due."""
    proto = ChallengeProtocol.from_dict(sess.protocol)
    obs = [Observation.from_dict(o) for o in sess.observations]
    expired = sess.status in (PROTO_OPEN,) and _aware(sess.expires_at) < datetime.now(timezone.utc)
    if expired:
        for o in obs:
            if o.status == "pending":
                o.status = STEP_EXPIRED
        sess.observations = [o.to_dict() for o in obs]
    answered = [o for o in obs if o.status != "pending"]
    res = Verifier.evaluate(proto, answered, expired=expired)
    sess.result = res.to_dict()
    if res.status != PROTO_OPEN and sess.completed_at is None:
        sess.completed_at = datetime.now(timezone.utc)
    sess.status = res.status


def _session_out(sess: ChallengeSession) -> ChallengeSessionOut:
    proto = ChallengeProtocol.from_dict(sess.protocol)
    obs = {o["step_index"]: o for o in sess.observations}
    steps = []
    for st in proto.steps:
        o = obs.get(st.index)
        current = o is not None and o["status"] == "pending" and sess.status == PROTO_OPEN
        steps.append(SessionStepOut(
            index=st.index, kind=st.kind, status=o["status"] if o else "not_issued",
            prompt=st.prompt if o else None,  # a step's prompt is only revealed once issued
            challenge_id=o["challenge_id"] if current else None,
            transcript=o.get("transcript") if o else None, match_score=o.get("match_score") if o else None,
            latency_seconds=o.get("latency_seconds") if o else None, audio_seconds=o.get("audio_seconds") if o else None,
            engine_outcome=o.get("engine_outcome") if o else None, verification_log_id=o.get("verification_log_id") if o else None,
        ))
    return ChallengeSessionOut(session_id=sess.id, mode=sess.mode, protocol_version=sess.protocol_version, status=sess.status,
                               claimed_user_id=sess.claimed_user_id, current_step=sess.current_step, steps=steps,
                               expires_at=sess.expires_at, result=sess.result)


def _get_session(db: Session, sess_id: uuid.UUID, user: User) -> ChallengeSession:
    sess = db.get(ChallengeSession, sess_id)
    if sess is None or sess.issued_to_id != user.id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown check.")
    _refresh_session(sess)
    return sess


@router.post("/challenge-sessions", response_model=ChallengeSessionOut, status_code=201)
def create_session(body: SessionCreateIn, user: User = Depends(require_family), db: Session = Depends(get_db)) -> ChallengeSessionOut:
    """Start a Quick Check (one phrase) or a Strong Check (four typed steps). Each step is a
    one-time challenge; the caller's answer for a step is sent to /verify with that step's
    challenge_id, and the session collects the per-step results and timings."""
    enforce("challenge_user", str(user.id))
    claimed = db.get(User, body.claimed_user_id)
    if claimed is None or claimed.family_id != user.family_id or claimed.member_status != MEMBER_ACTIVE:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That person is not in your family.")
    try:
        proto = ChallengeProtocol.generate(body.mode)
    except ValueError:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "mode must be quick or strong")
    ttl = get_settings().challenge_ttl_seconds * len(proto.steps)
    sess = ChallengeSession(issued_to_id=user.id, claimed_user_id=claimed.id, mode=proto.mode, protocol_version=proto.version,
                            protocol=proto.to_dict(), observations=[], status=PROTO_OPEN, current_step=0,
                            expires_at=datetime.now(timezone.utc) + timedelta(seconds=ttl))
    db.add(sess)
    db.flush()
    _issue_step(db, sess, 0)
    _refresh_session(sess)
    db.commit()
    return _session_out(sess)


@router.get("/challenge-sessions/{sess_id}", response_model=ChallengeSessionOut)
def get_session(sess_id: uuid.UUID, user: User = Depends(require_family), db: Session = Depends(get_db)) -> ChallengeSessionOut:
    sess = _get_session(db, sess_id, user)
    db.commit()
    return _session_out(sess)


@router.post("/challenge-sessions/{sess_id}/next", response_model=ChallengeSessionOut)
def next_step(sess_id: uuid.UUID, user: User = Depends(require_family), db: Session = Depends(get_db)) -> ChallengeSessionOut:
    """Issue the next step. Only after the current one was answered (its challenge consumed);
    a step can be re-issued only if it could not be judged (recognition failed)."""
    sess = _get_session(db, sess_id, user)
    if sess.status != PROTO_OPEN:
        raise HTTPException(status.HTTP_409_CONFLICT, f"This check is {sess.status}.")
    obs = {o["step_index"]: o for o in sess.observations}
    cur = obs.get(sess.current_step)
    if cur is not None and cur["status"] == "pending":
        raise HTTPException(status.HTTP_409_CONFLICT, "Answer the current step first.")
    nxt = sess.result.get("next_step") if sess.result else None  # a step we could not judge is re-issued
    if nxt is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Every step has been answered.")
    _issue_step(db, sess, nxt)
    _refresh_session(sess)
    db.commit()
    return _session_out(sess)


def _record_step(db: Session, challenge: ChallengeInput, evidence: dict, log_id: uuid.UUID, audio_seconds: float) -> dict | None:
    """After /verify consumed a session step: store the observation and re-evaluate the protocol."""
    if not challenge.challenge_id or challenge.status == CHALLENGE_USED:
        return None
    c = db.get(Challenge, uuid.UUID(challenge.challenge_id))
    if c is None or c.session_id is None:
        return None
    sess = db.get(ChallengeSession, c.session_id)
    proto = ChallengeProtocol.from_dict(sess.protocol)
    step = proto.steps[c.step_index]
    obs = [Observation.from_dict(o) for o in sess.observations]
    for o in obs:
        if o.step_index == c.step_index and o.challenge_id == str(c.id):
            # An upload for the wrong member burns the challenge but is not the caller's answer.
            asr_status = "unavailable" if challenge.status == "wrong_target" else challenge.status
            o.status = Verifier.step_status(step, challenge.match_score, asr_status)
            o.received_at = datetime.now(timezone.utc)
            o.audio_seconds = round(audio_seconds, 2)
            o.speech_seconds = evidence.get("speech_duration")
            o.transcript = challenge.recognized_text
            o.match_score = challenge.match_score
            o.verification_log_id = str(log_id)
            o.engine_outcome = evidence.get("decision")
            o.blocking_reasons = list(evidence.get("blocking_reasons") or [])
    sess.observations = [o.to_dict() for o in obs]
    c.status, c.passed = next((o.status for o in obs if o.challenge_id == str(c.id)), c.status), None
    c.passed = c.status == "passed"
    _refresh_session(sess)
    return {"session_id": str(sess.id), "mode": sess.mode, "status": sess.status, "step": c.step_index, "step_kind": c.kind,
            "step_status": c.status, **{k: v for k, v in (sess.result or {}).items() if k in ("steps_total", "steps_passed", "steps_failed", "next_step")}}


def _consume_challenge(db: Session, challenge_id: uuid.UUID | None, user: User, wav16k, claimed: User) -> ChallengeInput:
    """Look up, validate and mark used. Returns the engine's ChallengeInput; never raises for a bad challenge."""
    if challenge_id is None:
        return ChallengeInput(CHALLENGE_NOT_REQUESTED)
    c = db.get(Challenge, challenge_id)
    if c is None or c.issued_to_id != user.id:
        return ChallengeInput("invalid", str(challenge_id), detail="unknown challenge")
    now = datetime.now(timezone.utc)
    if c.used_at is not None:
        return ChallengeInput(CHALLENGE_USED, str(c.id), detail="challenge already used")
    c.used_at = now  # single use, whatever happens next
    if _aware(c.expires_at) < now:
        c.status = CHALLENGE_EXPIRED
        return ChallengeInput(CHALLENGE_EXPIRED, str(c.id), detail="challenge expired")
    if c.claimed_user_id is not None and c.claimed_user_id != claimed.id:
        c.status = "wrong_target"
        return ChallengeInput("wrong_target", str(c.id), detail="challenge was issued for a different family member")
    rec = get_recognizer()
    res = check_response(rec, c.phrase, wav16k)
    if c.session_id is not None and res.status in ("passed", "failed"):
        # A protocol step is scored by its own rule (ordered/contiguous for exact-answer steps).
        step = ChallengeProtocol.from_dict(db.get(ChallengeSession, c.session_id).protocol).steps[c.step_index]
        frac, detail = Verifier.score_step(step, res.recognized_text or "")
        res.status, res.match_score, res.detail = Verifier.step_status(step, frac, res.status), round(frac, 3), detail
    c.status, c.match_score, c.recognized_text, c.passed = res.status, res.match_score, res.recognized_text, res.status == "passed"
    c.asr_model, c.asr_hash = rec.name, rec.hash
    return ChallengeInput(res.status, str(c.id), res.match_score, res.recognized_text, rec.name, rec.version, rec.hash,
                          detail=str(res.detail.get("reason")) if res.detail.get("reason") else None)


@router.post("/verify", response_model=VerifyOut)
async def verify(
    claimed_user_id: uuid.UUID = Form(...),
    audio: UploadFile = File(...),
    challenge_id: uuid.UUID | None = Form(None),
    user: User = Depends(require_family),
    db: Session = Depends(get_db),
) -> VerifyOut:
    claimed = db.get(User, claimed_user_id)
    if claimed is None or claimed.family_id != user.family_id or claimed.member_status != MEMBER_ACTIVE:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That person is not in your family.")
    vp = claimed.voiceprint
    if vp is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"{claimed.display_name} has not enrolled a voiceprint yet. Use the family PIN."
        )
    # Limits both overall use and repeated probing of one person's voiceprint.
    enforce("verify_user", str(user.id))
    enforce("verify_target", f"{user.id}:{claimed.id}")

    wav, sr = await _read_audio(audio, VERIFY_MAX_SECONDS)
    try:
        wide, narrow = load_embeddings(vp)
    except (KeyError, ValueError) as exc:
        # Wrong or missing key: the voiceprint is unreadable. Fail closed, loudly.
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, f"Voiceprint cannot be read: {exc}")
    ref = VoiceprintRef(wideband=wide, narrowband=narrow, model=vp.model)
    from ..authn.channel import SR, resample

    wav16 = resample(wav, sr, SR)
    challenge = await run_in_threadpool(_consume_challenge, db, challenge_id, user, wav16, claimed)
    evidence = await run_in_threadpool(get_engine().verify, wav, sr, ref, challenge)

    first_spoof = next((r["score"] for r in evidence["spoof_detector_results"] if r["status"] == "ok"), None)
    log = VerificationLog(
        requested_by_id=user.id,
        claimed_user_id=claimed.id,
        score=evidence["speaker_similarity"],
        threshold=evidence["speaker_threshold"]["accept"],
        verdict=evidence["decision"],
        model=evidence["models"]["speaker"]["name"],
        speech_seconds=evidence["speech_duration"],
        spoof_score=first_spoof,
        channel=evidence["channel_classification"],
        evidence=evidence,
    )
    db.add(log)
    db.flush()
    if challenge.challenge_id and challenge.status not in ("invalid",):
        c = db.get(Challenge, uuid.UUID(challenge.challenge_id))
        if c is not None:
            c.verification_log_id = log.id
        step = _record_step(db, challenge, evidence, log.id, len(wav) / sr)
        if step:
            evidence["challenge_session"] = step
            log.evidence = evidence
    db.commit()
    return VerifyOut(
        check_id=log.id,
        outcome=evidence["decision"],
        authentication_confidence=evidence["authentication_confidence"],
        reasons=evidence["decision_reasons"],
        claimed_user_id=claimed.id,
        claimed_display_name=claimed.display_name,
        details=evidence,
    )
