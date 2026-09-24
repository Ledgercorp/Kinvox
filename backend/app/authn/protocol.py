"""Challenge protocol v2: a *sequence* of typed steps instead of one phrase.

Why. A single "say these words" phrase defeats a prerecorded clip but not a real-time
voice-conversion pipeline: the attacker hears the phrase and speaks it through the clone
(docs/EVALUATION.md, THREAT_MODEL.md §6b). Extra steps do not defeat that attacker either;
what they add is (1) more chances for the pipeline to slip (wrong order, wrong number,
long pauses), (2) steps that require *understanding* (reverse two words, add two numbers),
which a text-to-speech relay driven by an operator can still do but a scripted one cannot,
and (3) timing: every step records when it was issued, when the response arrived and how
long the response was, so response latency can be studied. Latency is **recorded, not
judged**: there is no calibrated latency threshold yet and none is applied.

Modes.  QUICK = one phrase step (Phase 3 behaviour).  STRONG = four steps of different
kinds. A Strong Check passes only when every step passes; any failure fails the check.

Nothing here decides on its own; `Verifier.evaluate()` returns a `ProtocolResult` that the
router stores and the UI shows next to the per-step engine outcomes.
"""

from __future__ import annotations

import secrets
from dataclasses import asdict, dataclass, field
from datetime import datetime

from .challenge import WORDS, _word_similarity, match_score, normalise, number_to_words

PROTOCOL_VERSION = "v2"
MODE_QUICK, MODE_STRONG = "quick", "strong"
KIND_PHRASE, KIND_REVERSE, KIND_NUMBERS, KIND_SUM = "phrase", "reverse", "numbers", "sum"

# Step-level status (a step is one Challenge row scored by challenge.check_response)
STEP_PENDING, STEP_PASSED, STEP_FAILED, STEP_ASR_FAILED, STEP_UNAVAILABLE, STEP_EXPIRED = (
    "pending", "passed", "failed", "asr_failed", "unavailable", "expired")
# Protocol-level status
PROTO_OPEN, PROTO_PASSED, PROTO_FAILED, PROTO_INCONCLUSIVE, PROTO_EXPIRED = (
    "open", "passed", "failed", "inconclusive", "expired")


def _pick_words(n: int) -> list[str]:
    words: list[str] = []
    while len(words) < n:
        w = WORDS[secrets.randbelow(len(WORDS))]
        if w not in words:
            words.append(w)
    return words


@dataclass
class Step:
    """One thing the caller is asked to do. `expected` is what the transcript must contain, in
    order; `prompt` is what the family member reads out; `spoken_hint` is the same expected
    answer in words (numbers spelt out), used by tests and by the clone harness."""

    index: int
    kind: str
    prompt: str
    expected: str
    min_fraction: float  # fraction of expected tokens that must be found, in order
    bits: float  # entropy of the expected answer, for the record

    @property
    def spoken_hint(self) -> str:
        return " ".join(number_to_words(int(t)) if t.isdigit() else t for t in self.expected.split())

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Step":
        return Step(**{k: d[k] for k in ("index", "kind", "prompt", "expected", "min_fraction", "bits")})


def make_step(index: int, kind: str) -> Step:
    if kind == KIND_PHRASE:
        words = _pick_words(3)
        n = 10 + secrets.randbelow(90)
        exp = " ".join(words + [str(n)])
        return Step(index, kind, f'Please say: "{exp}"', exp, 0.75, 3 * 8 + 6.5)
    if kind == KIND_REVERSE:
        a, b = _pick_words(2)
        return Step(index, kind, f'Say these two words in reverse order: "{a} {b}"', f"{b} {a}", 1.0, 16.0)
    if kind == KIND_NUMBERS:
        nums = [str(10 + secrets.randbelow(90)) for _ in range(3)]
        while len(set(nums)) < 3:
            nums = [str(10 + secrets.randbelow(90)) for _ in range(3)]
        return Step(index, kind, f'Please say these numbers: "{", ".join(nums)}"', " ".join(nums), 1.0, 3 * 6.5)
    if kind == KIND_SUM:
        a, b = 2 + secrets.randbelow(8), 2 + secrets.randbelow(8)
        return Step(index, kind, f"Ask: what is {a} plus {b}?", str(a + b), 1.0, 3.0)
    raise ValueError(kind)


MODES = {
    MODE_QUICK: (KIND_PHRASE,),
    MODE_STRONG: (KIND_PHRASE, KIND_REVERSE, KIND_NUMBERS, KIND_SUM),
}


@dataclass
class ChallengeProtocol:
    mode: str
    steps: list[Step]
    version: str = PROTOCOL_VERSION

    @staticmethod
    def generate(mode: str) -> "ChallengeProtocol":
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}")
        return ChallengeProtocol(mode, [make_step(i, k) for i, k in enumerate(MODES[mode])])

    @property
    def bits(self) -> float:
        return sum(s.bits for s in self.steps)

    def to_dict(self) -> dict:
        return {"mode": self.mode, "version": self.version, "steps": [s.to_dict() for s in self.steps]}

    @staticmethod
    def from_dict(d: dict) -> "ChallengeProtocol":
        return ChallengeProtocol(d["mode"], [Step.from_dict(s) for s in d["steps"]], d.get("version", PROTOCOL_VERSION))


@dataclass
class Observation:
    """What came back for one step. Times are server clock; `audio_seconds` is the clip length
    the caller's answer arrived in. `latency_seconds` = received - issued (includes the family
    member reading the prompt, the caller answering and the upload). Recorded, never judged."""

    step_index: int
    status: str
    issued_at: datetime
    received_at: datetime | None = None
    audio_seconds: float | None = None
    speech_seconds: float | None = None
    transcript: str | None = None
    match_score: float | None = None
    challenge_id: str | None = None
    verification_log_id: str | None = None
    engine_outcome: str | None = None  # the full engine decision on this step's audio
    blocking_reasons: list[str] = field(default_factory=list)

    @property
    def latency_seconds(self) -> float | None:
        if self.received_at is None:
            return None
        return round((self.received_at - self.issued_at).total_seconds(), 2)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["issued_at"] = self.issued_at.isoformat()
        d["received_at"] = self.received_at.isoformat() if self.received_at else None
        d["latency_seconds"] = self.latency_seconds
        return d

    @staticmethod
    def from_dict(d: dict) -> "Observation":
        d = dict(d)
        d.pop("latency_seconds", None)
        d["issued_at"] = datetime.fromisoformat(d["issued_at"])
        d["received_at"] = datetime.fromisoformat(d["received_at"]) if d.get("received_at") else None
        return Observation(**d)


@dataclass
class ProtocolResult:
    status: str  # open | passed | failed | inconclusive | expired
    steps_total: int
    steps_passed: int
    steps_failed: int
    steps_inconclusive: int
    next_step: int | None
    bits: float
    worst_engine_outcome: str | None
    latency_seconds: list[float | None]
    reasons: list[str]

    def to_dict(self) -> dict:
        return asdict(self)


_ENGINE_RANK = ["poor_audio", "could_not_verify", "likely_authentic", "possible_ai_voice", "no_match"]


def ordered_match(expected: str, recognized: str) -> tuple[float, dict]:
    exp, rec = normalise(expected), normalise(recognized)
    detail: dict = {"expected_tokens": exp, "recognized_tokens": rec, "matched": [], "mode": "ordered"}
    if not exp:
        return 0.0, detail
    if all(t.isdigit() for t in exp) and "".join(exp) in rec:
        detail["matched"] = [(t, "".join(exp), 1.0) for t in exp]
        return 1.0, detail
    # The run must start at the FIRST place the caller says any of the expected tokens: saying
    # the pair in both orders ("b a, a b") must not pass, and neither must a wrong answer that
    # is corrected later. A Strong Check step is answered once.
    start = next((i for i, r in enumerate(rec) if any(_word_similarity(t, r) >= 0.75 for t in exp)), None)
    if start is None:
        return 0.0, detail
    run, j = [], start
    for tok in exp:
        if j < len(rec) and _word_similarity(tok, rec[j]) >= 0.75:
            run.append((tok, rec[j], round(_word_similarity(tok, rec[j]), 2)))
            j += 1
        else:
            break
    detail["matched"] = run
    return len(run) / len(exp), detail


class Verifier:
    """Scores one step against its transcript, and the whole protocol against its observations."""

    @staticmethod
    def score_step(step: Step, transcript: str) -> tuple[float, dict]:
        """Phrase steps use the tolerant in-order matcher. Steps that must be answered exactly
        (reverse, numbers, sum) require the expected tokens as one contiguous, ordered run:
        the loose matcher would accept "teacher bicycle ... teacher bicycle" as the reversed
        pair because it may skip words between matches. A run of digits that Whisper glued
        together ("363868" for "36 38 68") counts as the numbers said in order."""
        if step.min_fraction < 1.0:
            return match_score(step.expected, transcript)
        return ordered_match(step.expected, transcript)

    @staticmethod
    def step_status(step: Step, fraction: float | None, asr_status: str) -> str:
        """Map challenge.check_response's status onto a step status, applying the step's own
        pass fraction (a two-token reverse step needs both tokens, in order)."""
        if asr_status in (STEP_ASR_FAILED, STEP_UNAVAILABLE, STEP_EXPIRED):
            return asr_status
        if fraction is None:
            return STEP_ASR_FAILED
        return STEP_PASSED if fraction >= step.min_fraction else STEP_FAILED

    @staticmethod
    def evaluate(protocol: ChallengeProtocol, observations: list[Observation], expired: bool = False) -> ProtocolResult:
        by_index = {o.step_index: o for o in observations}
        passed = sum(1 for o in observations if o.status == STEP_PASSED)
        failed = sum(1 for o in observations if o.status == STEP_FAILED)
        inconclusive = sum(1 for o in observations if o.status in (STEP_ASR_FAILED, STEP_UNAVAILABLE))
        expired = expired or any(o.status == STEP_EXPIRED for o in observations)
        total = len(protocol.steps)
        # A step that could not be judged (nothing heard, recogniser down, wrong upload) is not
        # held against the caller: it is issued again. Only a wrong answer fails the check.
        nxt = next((s.index for s in protocol.steps
                    if s.index not in by_index or by_index[s.index].status in (STEP_ASR_FAILED, STEP_UNAVAILABLE)), None)
        reasons: list[str] = []
        outcomes = [o.engine_outcome for o in observations if o.engine_outcome]
        worst = max(outcomes, key=lambda x: _ENGINE_RANK.index(x) if x in _ENGINE_RANK else -1) if outcomes else None
        if failed:
            status = PROTO_FAILED
            reasons.append(f"{failed} step(s) not answered correctly")
        elif expired:
            status = PROTO_EXPIRED
            reasons.append("time ran out before every step was answered")
            if inconclusive:
                reasons.append(f"{inconclusive} step(s) could not be judged (recognition failed)")
        elif nxt is not None:
            status = PROTO_OPEN
            if inconclusive:
                reasons.append(f"{inconclusive} step(s) could not be judged and will be asked again")
        else:
            status = PROTO_PASSED
        if worst in ("possible_ai_voice", "no_match"):
            reasons.append(f"a step's audio was judged {worst}")
        return ProtocolResult(status, total, passed, failed, inconclusive, nxt, round(protocol.bits, 1), worst,
                              [by_index[s.index].latency_seconds if s.index in by_index else None for s in protocol.steps],
                              reasons)
