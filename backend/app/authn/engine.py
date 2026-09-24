"""AuthenticationEngine: combines speaker similarity, spoof detection and audio
quality into one decision plus a structured evidence record.

Speaker similarity answers "does this sound like the claimed person?".
It does not answer "is the claimed person actually speaking?". The policy
below therefore never reports a match as authentic unless the spoof check
also ran, was trusted on this channel, and cleared the clip.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from ..voice import Embedder, cosine
from .antispoof import AntiSpoofDetector, SpoofResult
from .calibration import Calibration, Profile
from .channel import SR, resample, telephone
from .quality import AudioQuality, classify, measure

ENGINE_VERSION = "kinvox-authn/2.0"

# Outcomes, from the family member's point of view.
LIKELY_AUTHENTIC = "likely_authentic"
COULD_NOT_VERIFY = "could_not_verify"
POSSIBLE_AI_VOICE = "possible_ai_voice"
NO_MATCH = "no_match"
POOR_AUDIO = "poor_audio"

# authentication_confidence = how much the evidence supports "this is really them".
CONFIDENCE = {LIKELY_AUTHENTIC: "moderate", COULD_NOT_VERIFY: "low", POSSIBLE_AI_VOICE: "none", NO_MATCH: "none", POOR_AUDIO: "none"}

REPLAY_NOTE = (
    "No replay detector is deployed. A recording of the real person played back "
    "(or relayed live) is not distinguished from live speech."
)


@dataclass
class Decision:
    outcome: str
    confidence: str
    reasons: list[str]


def decide(
    quality: AudioQuality,
    profile: Profile | None,
    speaker_score: float | None,
    spoof: SpoofResult,
    calibration_status: str,
    extra_reasons: list[str] | None = None,
) -> Decision:
    """Pure decision policy. Order matters: each rule can only make the answer more cautious."""
    reasons = list(extra_reasons or [])

    if quality.level == "poor":
        return Decision(POOR_AUDIO, CONFIDENCE[POOR_AUDIO], reasons + quality.issues)

    if profile is None:
        reasons.append("channel_uncalibrated")

    spoof_ran = spoof.available and spoof.probability is not None
    can_flag = spoof_ran and profile is not None and profile.spoof_flag_reliable
    can_clear = can_flag and profile.clone_resistance_validated
    if not spoof_ran:
        reasons.append("spoof_check_unavailable")
    elif profile is not None and not profile.spoof_flag_reliable:
        reasons.append("spoof_check_unreliable_on_channel")

    matches = profile is not None and speaker_score is not None and speaker_score >= profile.speaker_accept

    # 1. Synthetic speech wins over everything else, including a strong voice match.
    if can_flag and spoof.probability >= profile.spoof_flag:
        reasons.append("synthetic_speech_detected")
        if matches:
            reasons.append("voice_resembles_claimed_person")
        return Decision(POSSIBLE_AI_VOICE, CONFIDENCE[POSSIBLE_AI_VOICE], reasons)

    # 2. Clear speaker mismatch, only on good audio: noise lowers genuine similarity, and on
    #    degraded audio a low score was measured to be too often a real caller.
    if profile is not None and speaker_score is not None and speaker_score < profile.speaker_reject:
        if quality.level == "good" and profile.speaker_reject_enabled:
            reasons.append("voice_mismatch")
            return Decision(NO_MATCH, CONFIDENCE[NO_MATCH], reasons)
        reasons.append("voice_does_not_appear_to_match")

    # 3. Everything required for "likely authentic".
    if speaker_score is None:
        reasons.append("speaker_similarity_unavailable")
    elif profile is not None and not matches and "voice_does_not_appear_to_match" not in reasons:
        reasons.append("speaker_similarity_inconclusive")
    if can_flag and not profile.clone_resistance_validated:
        # We have no measured evidence that a low spoof score rules out a good clone.
        reasons.append("clone_detection_unvalidated")
    elif can_clear and spoof.probability >= profile.spoof_clear:
        reasons.append("spoof_score_inconclusive")
    if quality.level == "degraded":
        reasons.append("audio_quality_degraded")

    blocking = [r for r in reasons if r not in ("calibration_provisional",)]
    if matches and can_clear and spoof.probability < profile.spoof_clear and quality.level == "good" and not blocking:
        reasons.append("voice_matches_claimed_person")
        reasons.append("no_synthetic_speech_detected")
        reasons.append("replay_not_assessed")
        if calibration_status != "validated":
            reasons.append("calibration_provisional")
        return Decision(LIKELY_AUTHENTIC, CONFIDENCE[LIKELY_AUTHENTIC], reasons)

    if matches:
        reasons.append("voice_resembles_claimed_person")
    return Decision(COULD_NOT_VERIFY, CONFIDENCE[COULD_NOT_VERIFY], reasons)


@dataclass
class VoiceprintRef:
    wideband: np.ndarray | None
    narrowband: np.ndarray | None
    model: str


@dataclass
class EnrollmentResult:
    accepted: bool
    reasons: list[str]
    wideband: np.ndarray | None = None
    narrowband: np.ndarray | None = None
    speech_seconds: float = 0.0
    evidence: dict = field(default_factory=dict)


class AuthenticationEngine:
    def __init__(
        self,
        speaker: Embedder,
        detector: AntiSpoofDetector,
        calibration: Calibration,
        enroll_min_speech_s: float,
        verify_min_speech_s: float,
    ) -> None:
        self.speaker = speaker
        self.detector = detector
        self.calibration = calibration
        self.enroll_min_speech_s = enroll_min_speech_s
        self.verify_min_speech_s = verify_min_speech_s

    # -- shared -------------------------------------------------------------

    def _prepare(self, wav: np.ndarray, sr: int, min_speech: float):
        wav16 = resample(wav, sr, SR)
        emb = self.speaker.embed(wav16, SR)
        quality = measure(wav16, raw_peak_input=wav)
        classify(quality, self.calibration.quality, min_speech, emb.speech_seconds)
        return wav16, emb, quality

    def _models(self) -> dict:
        return {"speaker": self.speaker.name, "antispoof": self.detector.name, "engine": ENGINE_VERSION}

    def _calibration_info(self) -> dict:
        return {"version": self.calibration.version, "status": self.calibration.status}

    # -- enrollment ---------------------------------------------------------

    def enroll(self, wav: np.ndarray, sr: int) -> EnrollmentResult:
        wav16, emb, quality = self._prepare(wav, sr, self.enroll_min_speech_s)
        evidence = {
            "audio_quality": quality.to_dict() | {"speech_s": round(emb.speech_seconds, 2)},
            "models": self._models(),
            "calibration": self._calibration_info(),
        }
        reasons: list[str] = []
        if quality.level != "good":
            # A voiceprint is the reference for every future check; only accept clean audio.
            reasons += quality.issues or ["audio_quality_degraded"]
            return EnrollmentResult(False, reasons, speech_seconds=emb.speech_seconds, evidence=evidence)

        profile = self.calibration.profiles.get(quality.channel)
        spoof = self.detector.score(wav16)
        evidence["spoof"] = spoof.to_dict()
        if not spoof.available or spoof.probability is None:
            return EnrollmentResult(False, ["spoof_check_unavailable"], speech_seconds=emb.speech_seconds, evidence=evidence)
        if profile is not None and profile.spoof_flag_reliable and spoof.probability >= profile.spoof_flag:
            # Stops someone enrolling a cloned voice as a family member's voiceprint.
            return EnrollmentResult(False, ["synthetic_speech_detected"], speech_seconds=emb.speech_seconds, evidence=evidence)

        if quality.channel == "narrowband":
            wide, narrow = None, emb.vector
        else:
            wide = emb.vector
            narrow = self.speaker.embed(telephone(wav16), SR).vector
        evidence["enrolled_channel"] = quality.channel
        return EnrollmentResult(True, [], wide, narrow, emb.speech_seconds, evidence)

    # -- verification -------------------------------------------------------

    def verify(self, wav: np.ndarray, sr: int, vp: VoiceprintRef) -> dict:
        wav16, emb, quality = self._prepare(wav, sr, self.verify_min_speech_s)
        extra: list[str] = []
        speaker_score = None
        comparison = None
        spoof = SpoofResult(available=self.detector.available, detail="skipped: poor audio")

        if quality.level != "poor":
            if vp.model != self.speaker.name:
                extra.append("voiceprint_model_outdated")
            elif quality.channel == "wideband" and vp.wideband is not None:
                speaker_score, comparison = cosine(emb.vector, vp.wideband), "wideband"
            elif quality.channel == "narrowband" and vp.narrowband is not None:
                speaker_score, comparison = cosine(emb.vector, vp.narrowband), "narrowband"
            elif quality.channel == "wideband" and vp.narrowband is not None:
                # Narrowband-only voiceprint: bring the trial down to the voiceprint's channel.
                trial = self.speaker.embed(telephone(wav16), SR).vector
                speaker_score, comparison = cosine(trial, vp.narrowband), "narrowband(simulated trial)"
            else:
                extra.append("voiceprint_missing_for_channel")
            spoof = self.detector.score(wav16)

        profile_name = comparison.split("(")[0] if comparison else quality.channel
        profile = self.calibration.profiles.get(profile_name)
        decision = decide(quality, profile, speaker_score, spoof, self.calibration.status, extra)

        return {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "decision": decision.outcome,
            "authentication_confidence": decision.confidence,
            "decision_reasons": decision.reasons,
            "speaker": {
                "similarity": None if speaker_score is None else round(speaker_score, 4),
                "comparison": comparison,
                "profile": profile_name if profile else None,
                "accept_threshold": profile.speaker_accept if profile else None,
                "reject_threshold": profile.speaker_reject if profile else None,
            },
            "spoof": spoof.to_dict()
            | {
                "clear_threshold": profile.spoof_clear if profile else None,
                "flag_threshold": profile.spoof_flag if profile else None,
                "flag_reliable_on_channel": profile.spoof_flag_reliable if profile else None,
                "clone_resistance_validated": profile.clone_resistance_validated if profile else None,
            },
            "audio_quality": quality.to_dict() | {"speech_s": round(emb.speech_seconds, 2)},
            "channel_classification": quality.channel,
            "replay": {"assessed": False, "note": REPLAY_NOTE},
            "models": self._models(),
            "calibration": self._calibration_info(),
        }
