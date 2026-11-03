"""Structured call evidence and the deterministic Kinvox policy (final authority).

Future design (NOT in any Phase 6 decision path): a local SmolLM-family agent (primary analyst)
and a local Gemma-family agent (skeptic/auditor) may READ this evidence and propose an
explanation or a user-facing message. They cannot change `risk_state`, `caller_type` or
`allowed_actions`, and no action here terminates a call: Phase 6 allows WARN at most.
No cloud model, no raw audio, no transcript leaves the device: the evidence below is numbers
and labels only.

Caller types
    HUMAN                    no synthetic evidence
    BENIGN_AUTOMATION        synthetic speech, and the caller does NOT claim to be an enrolled person
    SUSPECTED_IMPERSONATION  synthetic (or replay) evidence while the caller claims an enrolled identity,
                             or a claimed identity that does not match
    UNKNOWN                  evidence insufficient or a required detector unavailable
Synthetic speech alone never implies malice: an IVR, a voicemail greeting or an accessibility
voice is BENIGN_AUTOMATION unless it claims to be someone the user enrolled.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

RISK_STATES = ("NORMAL", "WATCH", "SUSPICIOUS", "HIGH_RISK")
CALLER_TYPES = ("HUMAN", "BENIGN_AUTOMATION", "SUSPECTED_IMPERSONATION", "UNKNOWN")
ACTIONS = ("NONE", "SHOW_INFO", "SUGGEST_VERIFY", "WARN")  # no automatic hang-up in Phase 6


@dataclass
class CallEvidence:
    claimed_identity: str | None            # enrolled person the caller claims to be (or None)
    speaker_match: str                      # MATCH | MISMATCH | INCONCLUSIVE | NOT_CLAIMED
    speaker_score: float | None
    spoof_evidence: str                     # NONE | WEAK | STRONG | UNAVAILABLE
    spoof_cusum: float | None
    automation_probability: float | None    # P(machine speech) from the CM, not a malice score
    replay_status: str                      # REPLAY_UNKNOWN | REPLAY_SUSPECTED | REPLAY_CLEAR
    network_identity_status: str            # e.g. PASSKEY_CONFIRMED | NOT_AVAILABLE (Path A, separate evidence)
    risk_state: str = "NORMAL"
    caller_type: str = "UNKNOWN"
    allowed_actions: list[str] = field(default_factory=lambda: ["NONE"])
    detectors_available: bool = True

    def to_dict(self) -> dict:
        return asdict(self)


def decide(e: CallEvidence) -> CallEvidence:
    """Deterministic policy. Fills caller_type and allowed_actions from the evidence."""
    if not e.detectors_available or e.spoof_evidence == "UNAVAILABLE":
        e.caller_type, e.allowed_actions = "UNKNOWN", ["SHOW_INFO", "SUGGEST_VERIFY"]
        return e
    synthetic = e.spoof_evidence in ("WEAK", "STRONG") or e.risk_state in ("SUSPICIOUS", "HIGH_RISK")
    claims = e.claimed_identity is not None
    if e.network_identity_status == "PASSKEY_CONFIRMED" and not synthetic:
        e.caller_type = "HUMAN"
        e.allowed_actions = ["SHOW_INFO"]
        return e
    if claims and (synthetic or e.speaker_match == "MISMATCH" or e.replay_status == "REPLAY_SUSPECTED"):
        e.caller_type = "SUSPECTED_IMPERSONATION"
        e.allowed_actions = ["WARN", "SUGGEST_VERIFY"] if e.risk_state == "HIGH_RISK" or e.spoof_evidence == "STRONG" else ["SUGGEST_VERIFY", "SHOW_INFO"]
    elif synthetic:
        e.caller_type = "BENIGN_AUTOMATION"
        e.allowed_actions = ["SHOW_INFO"]
    elif claims and e.speaker_match == "INCONCLUSIVE":
        e.caller_type = "UNKNOWN"
        e.allowed_actions = ["SUGGEST_VERIFY"]
    else:
        e.caller_type = "HUMAN"
        e.allowed_actions = ["NONE"]
    assert set(e.allowed_actions) <= set(ACTIONS)
    return e


def agent_view(e: CallEvidence) -> dict:
    """What a local language agent may read: evidence only, never audio or transcript."""
    d = e.to_dict()
    d["authority"] = "deterministic-policy"
    d["agent_may"] = ["explain", "summarise for the user", "flag disagreement for human review"]
    d["agent_may_not"] = ["change risk_state", "change caller_type", "change allowed_actions", "end the call"]
    return d
