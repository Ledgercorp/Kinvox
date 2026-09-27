"""The Kinvox-CM voice decision, as evaluated against docs/KINVOX_CM_SECURITY_BAR.md.

    ACCEPT  iff  speaker_score >= tau_spk  AND  fused CM logit < tau_cm  AND  every required
                 detector produced a score  AND  audio quality is usable

A missing required detector never becomes "clear": the fusion still produces a (more
suspicious) score from its learned missing offset, but acceptance is refused and the reason is
reported. This mirrors the app engine's rule that UNKNOWN never silently becomes CLEAR.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .fusion.fuse import Fusion


@dataclass
class Decision:
    accept: bool
    reasons: list[str] = field(default_factory=list)
    fused_logit: float | None = None
    speaker_score: float | None = None


@dataclass
class VoicePolicy:
    fusion: Fusion
    tau_cm: float
    tau_spk: float
    required: list[str]

    def decide(self, scores: dict[str, float | None], speaker_score: float | None, quality_ok: bool = True) -> Decision:
        reasons = []
        z = self.fusion.logit(scores)
        missing = [n for n in self.required if n in self.fusion.missing(scores)]
        if missing:
            reasons += [f"detector_unavailable:{n}" for n in missing]
        if speaker_score is None:
            reasons.append("speaker_score_unavailable")
        elif speaker_score < self.tau_spk:
            reasons.append("speaker_below_threshold")
        if z >= self.tau_cm:
            reasons.append("synthetic_speech_suspected")
        if not quality_ok:
            reasons.append("audio_quality_unusable")
        return Decision(accept=not reasons, reasons=reasons, fused_logit=z, speaker_score=speaker_score)

    @staticmethod
    def from_bundle(b: dict) -> "VoicePolicy":
        return VoicePolicy(Fusion(**b["fusion"]), float(b["thresholds"]["tau_cm"]), float(b["thresholds"]["tau_spk"]), list(b["fusion"]["names"]))
