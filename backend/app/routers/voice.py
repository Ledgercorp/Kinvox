import uuid

import numpy as np
from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from ..audio import AudioError, decode_audio
from ..authn.engine import VoiceprintRef
from ..authn.runtime import get_engine
from ..config import get_settings
from ..db import get_db
from ..models import User, VerificationLog, Voiceprint, utcnow
from ..ratelimit import enforce
from ..schemas import ConsentPhraseOut, EnrollOut, VerifyOut
from ..security import get_current_user, require_family
from ..voice import from_bytes, to_bytes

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
    audio: UploadFile = File(...),
    consent: bool = Form(...),
    user: User = Depends(require_family),
    db: Session = Depends(get_db),
) -> EnrollOut:
    if not consent:
        raise HTTPException(422, "Consent is required to enroll a voiceprint.")
    enforce("enroll_user", str(user.id))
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

    vp = user.voiceprint or Voiceprint(user_id=user.id)
    vp.embedding = to_bytes(result.wideband) if result.wideband is not None else None
    vp.embedding_narrowband = to_bytes(result.narrowband)
    vp.enroll_channel = result.evidence.get("enrolled_channel")
    vp.enroll_evidence = result.evidence
    vp.model = engine.speaker.name
    vp.speech_seconds = result.speech_seconds
    vp.consent_phrase = consent_phrase(user.display_name)
    vp.consented_at = vp.created_at = utcnow()
    db.add(vp)
    db.commit()
    return EnrollOut(enrolled_at=vp.created_at, speech_seconds=result.speech_seconds, model=vp.model, channel=vp.enroll_channel or "unknown")


@router.delete("/voiceprints/me", status_code=204)
def delete_voiceprint(user: User = Depends(get_current_user), db: Session = Depends(get_db)) -> None:
    if user.voiceprint is not None:
        db.delete(user.voiceprint)
        db.commit()


@router.post("/verify", response_model=VerifyOut)
async def verify(
    claimed_user_id: uuid.UUID = Form(...),
    audio: UploadFile = File(...),
    user: User = Depends(require_family),
    db: Session = Depends(get_db),
) -> VerifyOut:
    claimed = db.get(User, claimed_user_id)
    if claimed is None or claimed.family_id != user.family_id:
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
    ref = VoiceprintRef(
        wideband=from_bytes(vp.embedding) if vp.embedding else None,
        narrowband=from_bytes(vp.embedding_narrowband) if vp.embedding_narrowband else None,
        model=vp.model,
    )
    evidence = await run_in_threadpool(get_engine().verify, wav, sr, ref)

    log = VerificationLog(
        requested_by_id=user.id,
        claimed_user_id=claimed.id,
        score=evidence["speaker"]["similarity"],
        threshold=evidence["speaker"]["accept_threshold"],
        verdict=evidence["decision"],
        model=evidence["models"]["speaker"],
        speech_seconds=evidence["audio_quality"]["speech_s"],
        spoof_score=evidence["spoof"]["probability"],
        channel=evidence["channel_classification"],
        evidence=evidence,
    )
    db.add(log)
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
