"""Agent council interface (Phase 6: interface only, no model is loaded or required).

Roles
    analyst   (future: a local SmolLM-family model)  explains the evidence to the user
    skeptic   (future: a local Gemma-family model)   audits the analyst's text against the evidence
    policy    evidence_schema.decide                 the ONLY authority over caller_type / actions

Rules enforced here, not by prompt:
  * agents receive `agent_view(evidence)`: numbers and labels only, never audio or a transcript;
  * agents return text; `Council.review` copies the policy decision out before calling them and
    verifies afterwards that nothing changed; an agent that proposes an action is ignored;
  * no network: an agent must declare `local=True`; a non-local agent is refused;
  * no action can end a call (evidence_schema.ACTIONS has no hang-up action).
`TemplateAgent` is a deterministic stand-in so the product and tests can exercise the interface
without any language model.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Protocol

from .evidence_schema import ACTIONS, CallEvidence, agent_view, decide


class Agent(Protocol):
    name: str
    local: bool

    def respond(self, view: dict, draft: str | None = None) -> str: ...


@dataclass
class TemplateAgent:
    name: str = "template-analyst"
    local: bool = True

    def respond(self, view: dict, draft: str | None = None) -> str:
        if draft is not None:  # skeptic role: flag claims that the evidence does not support
            bad = [w for w in ("definitely", "certainly", "proven", "safe to trust") if w in draft.lower()]
            return "OK" if not bad else "DISAGREE: overclaims (" + ", ".join(bad) + ")"
        ct, rs = view["caller_type"], view["risk_state"]
        if ct == "SUSPECTED_IMPERSONATION":
            return (f"The voice claims to be {view['claimed_identity']} but shows signs of synthetic or replayed speech "
                    f"(risk {rs}). Consider verifying with a question only they would know, or call them back.")
        if ct == "BENIGN_AUTOMATION":
            return "This sounds like an automated or synthetic voice. That is normal for menus, voicemail or reading apps."
        if ct == "UNKNOWN":
            return "Kinvox could not reach a conclusion for this call."
        return "No warning signs so far."


@dataclass
class Review:
    decision: dict
    analyst: str
    skeptic: str
    disagreements: list[str] = field(default_factory=list)


class Council:
    def __init__(self, analyst: Agent, skeptic: Agent):
        for a in (analyst, skeptic):
            if not getattr(a, "local", False):
                raise PermissionError(f"{a.name}: only on-device agents are allowed (no cloud LLM)")
        self.analyst, self.skeptic = analyst, skeptic

    def review(self, evidence: CallEvidence) -> Review:
        decided = decide(evidence)
        frozen = copy.deepcopy(decided.to_dict())
        view = agent_view(decided)
        text = str(self.analyst.respond(copy.deepcopy(view)))[:1000]
        audit = str(self.skeptic.respond(copy.deepcopy(view), draft=text))[:1000]
        if decided.to_dict() != frozen:  # agents got copies; the decision object must be untouched
            raise RuntimeError("agent modified the policy decision")
        assert set(frozen["allowed_actions"]) <= set(ACTIONS)
        return Review(decision=frozen, analyst=text, skeptic=audit, disagreements=[audit] if audit.startswith("DISAGREE") else [])
