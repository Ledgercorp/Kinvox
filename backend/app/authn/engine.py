"""AuthenticationEngine v2: combines speaker similarity, one or more spoof
detectors, replay status, challenge-response and audio quality into one
decision plus a structured evidence record.

Speaker similarity answers "does this sound like the claimed person?". It
does not answer "is the claimed person actually speaking?". The policy below
is monotonic toward caution: extra evidence can only downgrade the outcome,
and missing security-critical evidence never upgrades it.
"""

from dataclasses import dataclass, field
from datetime import datetime, timezone

import numpy as np

from ..voice import Embedder, cosine
from .antispoof import SpoofDetector, SpoofResult
from .calibration import Calibration, Profile
from .channel import SR, resample, telephone
from .evidence import (
    CHALLENGE_NOT_REQUESTED,
    CHALLENGE_PASSED,
    ERROR,
    NOT_APPLICABLE,
    OK,
    REPLAY_CLEAR,
    REPLAY_SUSPECTED,
    REPLAY_UNKNOWN,
    SKIPPED,
    UNAVAILABLE,
    SignalEvidence,
)
from .quality import AudioQuality, classify, measure
from .replay import NoReplayDetector, ReplayDetector, ReplayResult

ENGINE_VERSION = "kinvox-authn/3.0"

# Outcomes, from the family member's point of view.
LIKELY_AUTHENTIC = "likely_authentic"
COULD_NOT_VERIFY = "could_not_verify"
POSSIBLE_AI_VOICE = "possible_ai_voice"
NO_MATCH = "no_match"
POOR_AUDIO = "poor_audio"

# authentication_confidence = how much the evidence supports "this is really them".
CONFIDENCE = {LIKELY_AUTHENTIC: "moderate", COULD_NOT_VERIFY: "low", POSSIBLE_AI_VOICE: "none", NO_MATCH: "none", POOR_AUDIO: "none"}

# Spoof consensus values.
CONSENSUS_FLAGGED = "flagged"  # at least one calibrated detector flagged the clip
CONSENSUS_CLEARED = "cleared"  # every required detector ran, is calibrated, and cleared it
CONSENSUS_INCONCLUSIVE = "inconclusive"  # ran, but at least one required detector is in its grey zone
CONSENSUS_UNAVAILABLE = "unavailable"  # a required detector did not run
CONSENSUS_UNCALIBRATED = "uncalibrated"  # no thresholds for this channel


@dataclass
class ChallengeInput:
    """Outcome of challenge-response verification, supplied by the router (the
    challenge lifecycle lives in the database). See challenge.py."""

    status: str = CHALLENGE_NOT_REQUESTED
    challenge_id: str | None = None
    match_score: float | None = None
    recognized_text: str | None = None
    asr_model: str | None = None
    asr_version: str | None = None
    asr_hash: str | None = None
    detail: str | None = None


@dataclass
class SpoofConsensus:
    status: str
    flagged_by: list[str] = field(default_factory=list)
    cleared_by: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    independent_flag: bool = False  # a flagging detector shares no training data with another that ran


@dataclass
class Decision:
    outcome: str
    confidence: str
    reasons: list[str]
    blocking: list[str]  # reasons that prevented a stronger outcome


# --------------------------------------------------------------------------- spoof consensus


def spoof_consensus(results: list[SignalEvidence], profile: Profile | None) -> SpoofConsensus:
    if profile is None or not profile.spoof:
        return SpoofConsensus(CONSENSUS_UNCALIBRATED)
    flagged, cleared, missing, grey = [], [], [], []
    ran_names = [r.model_name for r in results if r.status == OK]
    for r in results:
        t = profile.thresholds_for(r.model_name)
        if r.status == OK and (r.score is None or not np.isfinite(r.score)):
            # Corrupted or non-numeric evidence is never "cleared".
            r.status = ERROR
            r.failure_reason = r.failure_reason or "non-finite score"
        if r.status != OK or r.score is None:
            if r.model_name in _required(profile, results) or not ran_names:
                missing.append(r.model_name)
            continue
        if t is None:
            continue
        if t.flag_reliable and r.score >= t.flag:
            flagged.append(r.model_name)
        elif r.score < t.clear:
            cleared.append(r.model_name)
        else:
            grey.append(r.model_name)
    required = _required(profile, results)
    for name in required:
        if name not in ran_names and name not in missing:
            missing.append(name)
    if flagged:
        # Two detectors from different representation AND training-data families agreeing is
        # stronger evidence; two AASIST variants agreeing is one vote. Recorded for audit.
        det_by_name = {r.model_name: r for r in results}
        independent = any(
            f != other and _lineage_independent(det_by_name[f].detail.get("lineage"), det_by_name[other].detail.get("lineage"))
            for f in flagged
            for other in flagged
        )
        return SpoofConsensus(CONSENSUS_FLAGGED, flagged, cleared, missing, independent)
    if missing:
        return SpoofConsensus(CONSENSUS_UNAVAILABLE, flagged, cleared, missing)
    if grey or any(n not in cleared for n in required):
        return SpoofConsensus(CONSENSUS_INCONCLUSIVE, flagged, cleared, missing)
    return SpoofConsensus(CONSENSUS_CLEARED, flagged, cleared, missing)


def _lineage_independent(a: dict | None, b: dict | None) -> bool:
    if not a or not b:
        return False
    return a.get("representation_family") != b.get("representation_family") and a.get("training_dataset_family") != b.get("training_dataset_family")


def independent_families(results: list[SignalEvidence]) -> int:
    """Number of mutually independent detector lineages among detectors that ran."""
    seen: list[dict] = []
    for r in results:
        if r.status != OK:
            continue
        lin = r.detail.get("lineage")
        if lin and all(_lineage_independent(lin, s) for s in seen):
            seen.append(lin)
        elif lin and not seen:
            seen.append(lin)
    return len(seen)


def _required(profile: Profile, results: list[SignalEvidence]) -> list[str]:
    """Resolve calibration's required detector keys (prefixes) to the detector names that were configured."""
    out = []
    for key in profile.spoof_required:
        match = [r.model_name for r in results if r.model_name == key or r.model_name.startswith(key + "-") or r.model_name.startswith(key + "@")]
        out.extend(match or [key])
    return out


# --------------------------------------------------------------------------- decision policy


def decide(
    quality: AudioQuality,
    profile: Profile | None,
    speaker_score: float | None,
    consensus: SpoofConsensus,
    replay: ReplayResult,
    challenge: ChallengeInput,
    calibration_status: str,
    extra_reasons: list[str] | None = None,
) -> Decision:
    """Pure decision policy. Order matters: each rule can only make the answer more cautious."""
    reasons = list(extra_reasons or [])
    blocking: list[str] = []

    if quality.level == "poor":
        return Decision(POOR_AUDIO, CONFIDENCE[POOR_AUDIO], reasons + quality.issues, list(quality.issues))

    if profile is None:
        reasons.append("channel_uncalibrated")
        blocking.append("channel_uncalibrated")

    matches = profile is not None and speaker_score is not None and speaker_score >= profile.speaker_accept

    # 1. Synthetic speech wins over everything else, including a strong voice match.
    if consensus.status == CONSENSUS_FLAGGED:
        reasons.append("synthetic_speech_detected")
        if matches:
            reasons.append("voice_resembles_claimed_person")
        return Decision(POSSIBLE_AI_VOICE, CONFIDENCE[POSSIBLE_AI_VOICE], reasons, ["synthetic_speech_detected"])

    # 2. Clear speaker mismatch, only on good audio: noise lowers genuine similarity, and on
    #    degraded audio a low score was measured to be too often a real caller.
    if profile is not None and speaker_score is not None and speaker_score < profile.speaker_reject:
        if quality.level == "good" and profile.speaker_reject_enabled:
            reasons.append("voice_mismatch")
            return Decision(NO_MATCH, CONFIDENCE[NO_MATCH], reasons, ["voice_mismatch"])
        reasons.append("voice_does_not_appear_to_match")
        blocking.append("voice_does_not_appear_to_match")

    # 3. Everything required for "likely authentic". Each missing piece is a blocker.
    if speaker_score is None:
        blocking.append("speaker_similarity_unavailable")
    elif profile is not None and not matches and "voice_does_not_appear_to_match" not in reasons:
        blocking.append("speaker_similarity_inconclusive")

    if consensus.status == CONSENSUS_UNAVAILABLE:
        blocking.append("spoof_check_unavailable")
    elif consensus.status == CONSENSUS_UNCALIBRATED:
        blocking.append("spoof_check_uncalibrated")
    elif consensus.status == CONSENSUS_INCONCLUSIVE:
        blocking.append("spoof_score_inconclusive")
    if profile is not None and not profile.clone_resistance_validated:
        # No measured evidence that a low spoof score rules out a good clone.
        blocking.append("clone_detection_unvalidated")

    if replay.status == REPLAY_SUSPECTED:
        blocking.append("replay_suspected")
    elif replay.status != REPLAY_CLEAR:
        blocking.append("replay_not_assessed")  # UNKNOWN never counts as clear

    if challenge.status != CHALLENGE_PASSED:
        blocking.append(f"challenge_{challenge.status}")

    if quality.level == "degraded":
        blocking.append("audio_quality_degraded")

    reasons += [b for b in blocking if b not in reasons]

    if matches and not blocking:
        reasons += ["voice_matches_claimed_person", "no_synthetic_speech_detected", "challenge_passed", "replay_clear"]
        if calibration_status != "validated":
            reasons.append("calibration_provisional")
        return Decision(LIKELY_AUTHENTIC, CONFIDENCE[LIKELY_AUTHENTIC], reasons, [])

    if matches:
        reasons.append("voice_resembles_claimed_person")
    if replay.status == REPLAY_SUSPECTED:
        reasons.append("possible_replayed_recording")
    return Decision(COULD_NOT_VERIFY, CONFIDENCE[COULD_NOT_VERIFY], reasons, blocking)


# --------------------------------------------------------------------------- engine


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
        detectors: list[SpoofDetector],
        calibration: Calibration,
        enroll_min_speech_s: float,
        verify_min_speech_s: float,
        replay: ReplayDetector | None = None,
    ) -> None:
        self.speaker = speaker
        self.detectors = detectors
        self.replay_detector = replay or NoReplayDetector()
        self.calibration = calibration
        self.enroll_min_speech_s = enroll_min_speech_s
        self.verify_min_speech_s = verify_min_speech_s

    # Phase 2 compatibility: the first detector.
    @property
    def detector(self) -> SpoofDetector:
        return self.detectors[0]

    @detector.setter
    def detector(self, d: SpoofDetector) -> None:
        self.detectors = [d] + self.detectors[1:]

    # -- shared -------------------------------------------------------------

    def _prepare(self, wav: np.ndarray, sr: int, min_speech: float):
        wav16 = resample(wav, sr, SR)
        emb = self.speaker.embed(wav16, SR)
        quality = measure(wav16, raw_peak_input=wav)
        classify(quality, self.calibration.quality, min_speech, emb.speech_seconds)
        return wav16, emb, quality

    def models(self) -> dict:
        return {
            "engine": ENGINE_VERSION,
            "speaker": {"name": self.speaker.name, "hash": getattr(self.speaker, "hash", None)},
            "spoof": [{"name": d.name, "version": d.version, "hash": d.hash, "available": d.available} for d in self.detectors],
            "replay": {"name": self.replay_detector.name, "version": self.replay_detector.version, "hash": self.replay_detector.hash},
        }

    def model_hashes(self) -> dict:
        h = {self.speaker.name: getattr(self.speaker, "hash", None)}
        h.update({d.name: d.hash for d in self.detectors})
        h[f"replay:{self.replay_detector.name}"] = self.replay_detector.hash
        return h

    def _calibration_info(self) -> dict:
        return {"version": self.calibration.version, "status": self.calibration.status, "frozen": bool(self.calibration.frozen)}

    def _run_spoof(self, wav16: np.ndarray, profile: Profile | None, profile_name: str | None, channel: str) -> list[SignalEvidence]:
        out = []
        for d in self.detectors:
            t = profile.thresholds_for(d.name) if profile else None
            thr = {"clear": t.clear if t else None, "flag": t.flag if t else None}
            lin = getattr(d, "lineage", None)
            base = dict(signal="spoof", model_name=d.name, model_version=d.version, model_hash=d.hash,
                        threshold=thr, calibration_profile=profile_name if t else None, channel=channel,
                        detail={"lineage": {"model_family": lin.model_family, "representation_family": lin.representation_family,
                                            "training_dataset_family": lin.training_dataset_family} if lin else None,
                                "flag_reliable": t.flag_reliable if t else None})
            if not d.available:
                out.append(SignalEvidence(status=UNAVAILABLE, failure_reason=getattr(d, "reason", "unavailable"), **base))
                continue
            try:
                r = d.score(wav16)
            except Exception as exc:  # a crashing detector must not take the check down, but it is not "clear"
                out.append(SignalEvidence(status=ERROR, failure_reason=f"{type(exc).__name__}: {exc}", **base))
                continue
            if not r.available or r.probability is None:
                out.append(SignalEvidence(status=UNAVAILABLE, failure_reason=r.detail, **base))
                continue
            base["detail"].update({"max_window": r.max_window, "windows": r.windows})
            out.append(SignalEvidence(status=OK if t else NOT_APPLICABLE, score=r.probability,
                                      failure_reason=None if t else "no thresholds for this channel", **base))
        return out

    # -- enrollment ---------------------------------------------------------

    def enroll(self, wav: np.ndarray, sr: int) -> EnrollmentResult:
        wav16, emb, quality = self._prepare(wav, sr, self.enroll_min_speech_s)
        evidence = {
            "audio_quality": quality.to_dict() | {"speech_s": round(emb.speech_seconds, 2)},
            "models": self.models(),
            "calibration": self._calibration_info(),
        }
        if quality.level != "good":
            # A voiceprint is the reference for every future check; only accept clean audio.
            reasons = quality.issues or ["audio_quality_degraded"]
            return EnrollmentResult(False, reasons, speech_seconds=emb.speech_seconds, evidence=evidence)

        profile = self.calibration.profiles.get(quality.channel)
        spoof_ev = self._run_spoof(wav16, profile, quality.channel, quality.channel)
        consensus = spoof_consensus(spoof_ev, profile)
        evidence["spoof_detector_results"] = [e.to_dict() for e in spoof_ev]
        evidence["spoof_consensus"] = consensus.status
        if consensus.status in (CONSENSUS_UNAVAILABLE, CONSENSUS_UNCALIBRATED):
            return EnrollmentResult(False, ["spoof_check_unavailable"], speech_seconds=emb.speech_seconds, evidence=evidence)
        if consensus.status == CONSENSUS_FLAGGED:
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

    def verify(self, wav: np.ndarray, sr: int, vp: VoiceprintRef, challenge: ChallengeInput | None = None) -> dict:
        challenge = challenge or ChallengeInput()
        wav16, emb, quality = self._prepare(wav, sr, self.verify_min_speech_s)
        extra: list[str] = []
        speaker_score = None
        comparison = None
        spoof_ev: list[SignalEvidence] = []
        replay = ReplayResult(REPLAY_UNKNOWN, detail="skipped: poor audio")
        profile_name = quality.channel
        profile = None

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
            profile_name = comparison.split("(")[0] if comparison else quality.channel
            profile = self.calibration.profiles.get(profile_name)
            spoof_ev = self._run_spoof(wav16, profile, profile_name if profile else None, quality.channel)
            try:
                replay = self.replay_detector.check(wav16, quality.channel, {"voiceprint_model": vp.model})
            except Exception as exc:
                replay = ReplayResult(REPLAY_UNKNOWN, detail=f"replay detector error: {type(exc).__name__}: {exc}")
        else:
            spoof_ev = [
                SignalEvidence(signal="spoof", model_name=d.name, model_version=d.version, model_hash=d.hash,
                               status=SKIPPED, failure_reason="poor audio", channel=quality.channel)
                for d in self.detectors
            ]

        consensus = spoof_consensus(spoof_ev, profile) if quality.level != "poor" else SpoofConsensus(CONSENSUS_UNAVAILABLE)
        decision = decide(quality, profile, speaker_score, consensus, replay, challenge, self.calibration.status, extra)

        speaker_ev = SignalEvidence(
            signal="speaker", model_name=self.speaker.name, model_version=None, model_hash=getattr(self.speaker, "hash", None),
            status=OK if speaker_score is not None else (SKIPPED if quality.level == "poor" else NOT_APPLICABLE),
            score=speaker_score,
            threshold={"accept": profile.speaker_accept if profile else None, "reject": profile.speaker_reject if profile else None},
            calibration_profile=profile_name if profile else None, channel=quality.channel,
            failure_reason=None if speaker_score is not None else (extra[0] if extra else "poor audio"),
            detail={"comparison": comparison, "reject_enabled": profile.speaker_reject_enabled if profile else None},
        )
        replay_ev = SignalEvidence(
            signal="replay", model_name=self.replay_detector.name, model_version=self.replay_detector.version,
            model_hash=self.replay_detector.hash, status=OK if replay.status != REPLAY_UNKNOWN else UNAVAILABLE,
            score=replay.score, channel=quality.channel, failure_reason=replay.detail if replay.status == REPLAY_UNKNOWN else None,
            detail={"status": replay.status},
        )
        challenge_ev = SignalEvidence(
            signal="challenge", model_name=challenge.asr_model or "none", model_version=challenge.asr_version,
            model_hash=challenge.asr_hash, status=OK if challenge.status in (CHALLENGE_PASSED, "failed") else UNAVAILABLE,
            score=challenge.match_score, channel=quality.channel,
            failure_reason=None if challenge.status == CHALLENGE_PASSED else challenge.detail or challenge.status,
            detail={"status": challenge.status, "challenge_id": challenge.challenge_id, "recognized_text": challenge.recognized_text},
        )

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "engine": ENGINE_VERSION,
            "decision": decision.outcome,
            "authentication_confidence": decision.confidence,
            "decision_reasons": decision.reasons,
            "blocking_reasons": decision.blocking,
            # speaker
            "speaker_similarity": speaker_ev.score,
            "speaker_profile": profile_name if profile else None,
            "speaker_threshold": speaker_ev.threshold,
            "speaker": speaker_ev.to_dict(),
            # spoof
            "spoof_detector_results": [e.to_dict() for e in spoof_ev],
            "spoof_consensus": {
                "status": consensus.status, "flagged_by": consensus.flagged_by, "cleared_by": consensus.cleared_by,
                "missing": consensus.missing, "independent_flag": consensus.independent_flag,
                "independent_families_ran": independent_families(spoof_ev),
                "required": profile.spoof_required if profile else None,
                "clone_resistance_validated": profile.clone_resistance_validated if profile else None,
            },
            # replay
            "replay_status": replay.status,
            "replay_score": replay.score,
            "replay": replay_ev.to_dict(),
            # challenge
            "challenge_status": challenge.status,
            "challenge_match": challenge.match_score,
            "challenge": challenge_ev.to_dict(),
            # audio
            "audio_quality": quality.to_dict() | {"speech_s": round(emb.speech_seconds, 2)},
            "channel_profile": profile_name if profile else None,
            "channel_classification": quality.channel,
            "speech_duration": round(emb.speech_seconds, 2),
            # provenance
            "calibration": self._calibration_info(),
            "calibration_version": self.calibration.version,
            "models": self.models(),
            "model_versions": {"engine": ENGINE_VERSION, "speaker": self.speaker.name,
                               "spoof": [d.name for d in self.detectors], "replay": self.replay_detector.name,
                               "asr": challenge.asr_model},
            "model_hashes": self.model_hashes() | ({f"asr:{challenge.asr_model}": challenge.asr_hash} if challenge.asr_model else {}),
        }
