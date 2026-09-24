import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool

from ..audio import AudioError, decode_audio
from ..config import get_settings
from ..db import get_db
from ..models import User, VerificationLog, Voiceprint, utcnow
from ..schemas import ConsentPhraseOut, EnrollOut, VerifyOut
from ..security import get_current_user, require_family
from ..voice import Embedding, cosine, from_bytes, get_embedder, to_bytes, verdict_for

router = APIRouter(prefix="/api", tags=["voice"])

ENROLL_MAX_SECONDS = 30.0
VERIFY_MAX_SECONDS = 120.0


def consent_phrase(name: str) -> str:
    return (
        f"My name is {name}. I am recording my voice for Kinvox so my family can check that it is "
        "really me when I call. I agree to Kinvox storing a voiceprint made from this recording, "
        "and I know I can delete it at any time. The quick brown fox jumps over the lazy dog, "
        "and my family will always know my real voice."
    )


async def _embed_upload(audio: UploadFile, min_speech: float, max_seconds: float) -> Embedding:
    settings = get_settings()
    data = await audio.read(settings.max_upload_mb * 1024 * 1024 + 1)
    if len(data) > settings.max_upload_mb * 1024 * 1024:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Audio file is too large.")
    try:
        wav, sr = decode_audio(data)
    except AudioError as exc:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, str(exc))
    if len(wav) / sr > max_seconds:
        raise HTTPException(
            422, f"Clip is too long; keep it under {int(max_seconds)} seconds."
        )

    emb = await run_in_threadpool(get_embedder().embed, wav, sr)
    if emb.speech_seconds < min_speech:
        raise HTTPException(
            422,
            f"Only {emb.speech_seconds:.1f}s of speech detected; need at least {min_speech:.0f}s. "
            "Speak clearly and close to the microphone.",
        )
    return emb


@router.get("/voiceprints/consent-phrase", response_model=ConsentPhraseOut)
def get_consent_phrase(user: User = Depends(get_current_user)) -> ConsentPhraseOut:
    return ConsentPhraseOut(
        phrase=consent_phrase(user.display_name),
        min_seconds=10,
        max_seconds=15,
    )


@router.post("/voiceprints/enroll", response_model=EnrollOut, status_code=201)
async def enroll(
    audio: UploadFile = File(...),
    consent: bool = Form(...),
    user: User = Depends(require_family),
    db: Session = Depends(get_db),
) -> EnrollOut:
    if not consent:
        raise HTTPException(422, "Consent is required to enroll a voiceprint.")
    settings = get_settings()
    emb = await _embed_upload(audio, settings.enroll_min_speech_s, ENROLL_MAX_SECONDS)

    vp = user.voiceprint or Voiceprint(user_id=user.id)
    vp.embedding = to_bytes(emb.vector)
    vp.model = get_embedder().name
    vp.speech_seconds = emb.speech_seconds
    vp.consent_phrase = consent_phrase(user.display_name)
    vp.consented_at = vp.created_at = utcnow()
    db.add(vp)
    db.commit()
    return EnrollOut(enrolled_at=vp.created_at, speech_seconds=emb.speech_seconds, model=vp.model)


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
    settings = get_settings()
    claimed = db.get(User, claimed_user_id)
    if claimed is None or claimed.family_id != user.family_id:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That person is not in your family.")
    vp = claimed.voiceprint
    if vp is None:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"{claimed.display_name} has not enrolled a voiceprint yet. Use the family PIN."
        )
    embedder = get_embedder()
    if vp.model != embedder.name:
        raise HTTPException(
            status.HTTP_409_CONFLICT, f"{claimed.display_name} needs to re-enroll (voice model was upgraded)."
        )

    emb = await _embed_upload(audio, settings.verify_min_speech_s, VERIFY_MAX_SECONDS)
    score = cosine(emb.vector, from_bytes(vp.embedding))
    verdict = verdict_for(score, settings.match_threshold)

    db.add(
        VerificationLog(
            requested_by_id=user.id,
            claimed_user_id=claimed.id,
            score=score,
            threshold=settings.match_threshold,
            verdict=verdict,
            model=embedder.name,
            speech_seconds=emb.speech_seconds,
        )
    )
    db.commit()
    return VerifyOut(
        verdict=verdict,
        score=round(score, 4),
        threshold=settings.match_threshold,
        claimed_user_id=claimed.id,
        claimed_display_name=claimed.display_name,
        speech_seconds=round(emb.speech_seconds, 2),
        model=embedder.name,
    )
