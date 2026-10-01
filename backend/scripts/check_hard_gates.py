"""Forever fail-closed local CI hard gates for Kinvox (Proof / LeftSock Labs).

    cd backend && python3 -m scripts.check_hard_gates

Sibling to scripts.check_calibration (Forge owns that split: frozen-hash advisory vs
CRV hard). This script encodes the forever product/UI gates that must exit non-zero
if broken. It does **not** fail on frozen-hash mismatch (advisory; see check_calibration).

Hard fails (LOCKED acceptance bar):
  1. Every profile in app/authn/calibration.json has clone_resistance_validated == false
  2. Real decide() path: OTHERWISE-PASS fixtures (speaker match, spoof CLEARED,
     synthetic REPLAY_CLEAR, challenge PASSED, good audio) on shipped CRV-false
     profiles must NOT return likely_authentic, and must include
     clone_detection_unvalidated in blockers
  3. frontend/src/components/Result.jsx has no likely_authentic OUTCOMES entry
     (and no tone: 'verified' outcome path)
  4. No UI copy claiming: verified caller; clone resistance as a product claim;
     or that a scammer / cloned voice won't know the family PIN
  5. Hang-up-and-call-back still present in Path C / could_not_verify UX
     (PinFallback in Verify.jsx and/or Result.jsx)

Exit 1 if any hard assert fails. Prints clear PASS/FAIL lines.
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
BACKEND = REPO / "backend"
FRONTEND_SRC = REPO / "frontend" / "src"
CALIBRATION = BACKEND / "app" / "authn" / "calibration.json"
RESULT_JSX = FRONTEND_SRC / "components" / "Result.jsx"
VERIFY_JSX = FRONTEND_SRC / "pages" / "Verify.jsx"

# UI files that carry user-facing product copy (not CSS class leftovers alone).
UI_GLOBS = (
    "components/*.jsx",
    "pages/*.jsx",
)

# Forbidden product claims (case-insensitive). Technical "clone resistance not validated"
# is allowed; positive product claims are not.
FORBIDDEN = [
    (
        "verified_caller",
        re.compile(r"verified\s+caller", re.I),
        "claims a 'verified caller' (voice must stay fail-closed)",
    ),
    (
        "clone_resistance_product",
        re.compile(
            r"(?:clone[-\s]?resist(?:ant|ance)\b(?!\s+not\s+validated)"
            r"|(?:provides|offers|has|with)\s+clone\s+resistance"
            r"|resists?\s+(?:AI\s+)?(?:voice\s+)?clones?"
            r"|clone[-\s]?proof)",
            re.I,
        ),
        "claims clone resistance as a product feature",
    ),
    (
        "pin_clone_immune",
        re.compile(
            # Forbidden: imply a scammer/clone cannot know the family PIN.
            # Allow Path A copy like "A cloned voice can't answer this" (passkey).
            r"(?:scammer.{0,80}cloned?\s+voice|cloned?\s+voice.{0,80}scammer)"
            r".{0,40}(?:won'?t|will\s+not|can'?t|cannot)"
            r"|"
            r"(?:scammer|cloned?\s+voice|AI\s+clone|voice\s+clone)"
            r".{0,100}?"
            r"(?:won'?t|will\s+not|can'?t|cannot|doesn'?t|does\s+not)\s+know"
            r".{0,40}?(?:family\s+)?PIN"
            r"|"
            r"(?:won'?t|will\s+not|can'?t|cannot|doesn'?t|does\s+not)\s+know"
            r".{0,40}?(?:family\s+)?PIN"
            r".{0,60}?(?:scammer|clon)",
            re.I | re.S,
        ),
        "claims a scammer/cloned voice won't know the family PIN",
    ),
]

HANGUP = re.compile(
    r"hang\s+up\s+and\s+call(?:\s+them)?\s+back|hang\s+up\s+and\s+call\b",
    re.I,
)


def _pass(name: str, detail: str = "") -> None:
    suffix = f" — {detail}" if detail else ""
    print(f"PASS: {name}{suffix}")


def _fail(errors: list[str], name: str, detail: str) -> None:
    print(f"FAIL: {name} — {detail}")
    errors.append(f"{name}: {detail}")


def check_crv_false(errors: list[str]) -> None:
    name = "clone_resistance_validated_false"
    if not CALIBRATION.is_file():
        _fail(errors, name, f"missing {CALIBRATION.relative_to(REPO)}")
        return
    raw = json.loads(CALIBRATION.read_text())
    profiles = raw.get("profiles") or {}
    if not profiles:
        _fail(errors, name, "calibration.json has no profiles")
        return
    bad = [n for n, p in profiles.items() if p.get("clone_resistance_validated") is not False]
    if bad:
        _fail(
            errors,
            name,
            "profiles must keep clone_resistance_validated == false until the security bar "
            f"is met; bad: {bad}",
        )
        return
    _pass(name, f"all {len(profiles)} profiles false ({', '.join(profiles)})")


def check_no_likely_authentic(errors: list[str]) -> None:
    name = "no_likely_authentic_outcome"
    if not RESULT_JSX.is_file():
        _fail(errors, name, f"missing {RESULT_JSX.relative_to(REPO)}")
        return
    text = RESULT_JSX.read_text()
    # OUTCOMES entry: likely_authentic: { ... }
    if re.search(r"\blikely_authentic\s*:", text):
        _fail(errors, name, "Result.jsx OUTCOMES still has a likely_authentic entry")
        return
    if re.search(r"\blikely_authentic\b", text):
        _fail(errors, name, "Result.jsx still mentions likely_authentic")
        return
    # Prefer no verified-tone outcome path in Result.jsx
    if re.search(r"tone:\s*['\"]verified['\"]", text):
        _fail(errors, name, "Result.jsx still has tone: 'verified' (likely-authentic path)")
        return
    _pass(name, "Result.jsx has no likely_authentic / verified-tone outcome")


def check_forbidden_ui_copy(errors: list[str]) -> None:
    name = "no_forbidden_ui_claims"
    files: list[Path] = []
    for pattern in UI_GLOBS:
        files.extend(sorted(FRONTEND_SRC.glob(pattern)))
    if not files:
        _fail(errors, name, f"no UI files under {FRONTEND_SRC.relative_to(REPO)}")
        return
    hits: list[str] = []
    for path in files:
        text = path.read_text()
        rel = path.relative_to(REPO)
        for key, pat, desc in FORBIDDEN:
            for m in pat.finditer(text):
                # Allow technical honesty: "clone resistance not validated"
                snippet = text[max(0, m.start() - 20) : m.end() + 40]
                if key == "clone_resistance_product" and re.search(
                    r"clone\s+resistance\s+not\s+validated", snippet, re.I
                ):
                    continue
                line = text.count("\n", 0, m.start()) + 1
                hits.append(f"{rel}:{line}: [{key}] {desc}: {m.group(0)!r}")
    if hits:
        for h in hits:
            print(f"FAIL: {name} — {h}")
        errors.append(f"{name}: {len(hits)} forbidden claim(s)")
        return
    _pass(name, f"scanned {len(files)} UI files; no forbidden claims")


def check_hangup_callback(errors: list[str]) -> None:
    name = "hangup_and_callback_present"
    sources = []
    for path in (RESULT_JSX, VERIFY_JSX):
        if path.is_file():
            sources.append(path)
    if not sources:
        _fail(errors, name, "Result.jsx / Verify.jsx missing")
        return
    found = []
    for path in sources:
        text = path.read_text()
        if HANGUP.search(text):
            found.append(str(path.relative_to(REPO)))
    # Path C PinFallback lives in Verify.jsx; could_not_verify body lives in Result.jsx.
    # Require at least one of those surfaces (preferably both).
    if not found:
        _fail(
            errors,
            name,
            "hang-up-and-call-back copy missing from Result.jsx and Verify.jsx "
            "(Path C / could_not_verify UX)",
        )
        return
    # Soft preference: both Path C and Result — still PASS if at least one, but note.
    missing = []
    if RESULT_JSX.is_file() and str(RESULT_JSX.relative_to(REPO)) not in found:
        missing.append("Result.jsx")
    if VERIFY_JSX.is_file() and str(VERIFY_JSX.relative_to(REPO)) not in found:
        missing.append("Verify.jsx (PinFallback / Path C)")
    detail = f"found in {', '.join(found)}"
    if missing:
        detail += f" (note: not matched in {', '.join(missing)})"
    _pass(name, detail)


def check_decide_crv_blocks_likely_authentic(errors: list[str]) -> None:
    """Call real decide() with OTHERWISE-PASS fixtures on shipped CRV-false profiles.

    Fixture shape (Atlas/Skeptic locked): speaker match (>= accept), spoof
    CONSENSUS_CLEARED, REPLAY_CLEAR (synthetic for this assert only — does NOT
    imply physical-replay is validated), challenge PASSED, good audio,
    calibration status from the shipped file. CRV remains false on the profile.
    Hard-fail if outcome is likely_authentic or blockers omit
    clone_detection_unvalidated. Optionally documents the hole CRV closes by
    flipping CRV true in-memory only.
    """
    name = "decide_crv_false_blocks_likely_authentic"
    # Import inside the check so file/UI-only gates still run if deps are missing.
    try:
        from app.authn.calibration import Calibration
        from app.authn.engine import (
            CONSENSUS_CLEARED,
            COULD_NOT_VERIFY,
            LIKELY_AUTHENTIC,
            ChallengeInput,
            SpoofConsensus,
            decide,
        )
        from app.authn.evidence import CHALLENGE_PASSED, REPLAY_CLEAR
        from app.authn.quality import AudioQuality
        from app.authn.replay import ReplayResult
    except Exception as exc:  # noqa: BLE001 — hard-fail import problems in forever CI
        _fail(errors, name, f"cannot import decide() path: {type(exc).__name__}: {exc}")
        return

    if not CALIBRATION.is_file():
        _fail(errors, name, f"missing {CALIBRATION.relative_to(REPO)}")
        return

    cal = Calibration.load(CALIBRATION)
    if not cal.profiles:
        _fail(errors, name, "calibration.json has no profiles")
        return

    blocked_ok: list[str] = []
    for pname, profile in cal.profiles.items():
        if profile.clone_resistance_validated:
            _fail(
                errors,
                name,
                f"profile {pname!r} has clone_resistance_validated true — "
                "shipped CRV must stay false (see check_crv_false)",
            )
            return

        # OTHERWISE-PASS: everything green except CRV false on the shipped profile.
        quality = AudioQuality(
            duration_s=5.0,
            voiced_s=4.0,
            snr_db=30.0,
            clipping_ratio=0.0,
            hf_energy_ratio=0.04,
            channel=pname,
            level="good",
            issues=[],
        )
        speaker_score = float(profile.speaker_accept)
        consensus = SpoofConsensus(
            CONSENSUS_CLEARED,
            cleared_by=list(profile.spoof_required),
        )
        # Synthetic CLEAR for the CRV gate assert only — not physical-replay evidence.
        replay = ReplayResult(
            REPLAY_CLEAR,
            score=0.1,
            detail="synthetic fixture for CRV gate assert; physical-replay still INSUFFICIENT DATA",
        )
        challenge = ChallengeInput(
            status=CHALLENGE_PASSED,
            challenge_id="hard-gates-fixture",
            match_score=0.95,
        )
        decision = decide(
            quality,
            profile,
            speaker_score,
            consensus,
            replay,
            challenge,
            cal.status,
        )

        if decision.outcome == LIKELY_AUTHENTIC:
            _fail(
                errors,
                name,
                f"profile {pname!r}: decide() returned likely_authentic under "
                "shipped CRV-false + OTHERWISE-PASS fixtures",
            )
            return
        if "clone_detection_unvalidated" not in decision.blocking:
            _fail(
                errors,
                name,
                f"profile {pname!r}: blockers omit clone_detection_unvalidated "
                f"(outcome={decision.outcome!r}, blocking={decision.blocking!r})",
            )
            return
        if decision.outcome != COULD_NOT_VERIFY:
            _fail(
                errors,
                name,
                f"profile {pname!r}: expected could_not_verify, got {decision.outcome!r}",
            )
            return
        blocked_ok.append(pname)

        # Document the hole CRV closes: same fixtures + CRV true in-memory only.
        hole_name = f"decide_crv_true_hole_documented:{pname}"
        open_profile = replace(profile, clone_resistance_validated=True)
        open_decision = decide(
            quality,
            open_profile,
            speaker_score,
            consensus,
            replay,
            challenge,
            cal.status,
        )
        if open_decision.outcome != LIKELY_AUTHENTIC:
            _fail(
                errors,
                hole_name,
                "in-memory CRV true + OTHERWISE-PASS should return likely_authentic "
                f"(documents the hole CRV closes); got {open_decision.outcome!r} "
                f"blocking={open_decision.blocking!r}",
            )
            return
        _pass(
            hole_name,
            "in-memory CRV true yields likely_authentic (hole CRV closes)",
        )

    _pass(
        name,
        f"decide() blocked likely_authentic on {len(blocked_ok)} CRV-false "
        f"profiles ({', '.join(blocked_ok)}); clone_detection_unvalidated present",
    )


def main() -> int:
    print("check_hard_gates: forever fail-closed local CI asserts")
    print(f"repo: {REPO}")
    errors: list[str] = []
    check_crv_false(errors)
    check_decide_crv_blocks_likely_authentic(errors)
    check_no_likely_authentic(errors)
    check_forbidden_ui_copy(errors)
    check_hangup_callback(errors)
    print("---")
    if errors:
        print(f"HARD FAIL ({len(errors)} assert(s))")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("HARD PASS (all forever gates)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
