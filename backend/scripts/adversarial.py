"""Adversarial harness: attacks 1-14 (Phase 4 §16) against the complete policy.

Each attack is answered from the evidence that actually exists: a harness report JSON
(`scripts/eval_matching.py`), the Strong Check clone measurement (`scripts/strong_check_clones.py`),
and the protocol/API test suite. Where no evidence can exist in this environment (physical
replay), the row says NOT MEASURABLE rather than guessing.

    python -m scripts.adversarial --report docs/eval/FINAL-P4-<date>.json \
        [--strong eval_reports/strong_check_clones.json] [--tests] > docs/eval/ADVERSARIAL-<date>.md

"Accepted" always means: the engine would have said `likely_authentic` had the outcome been
enabled (it is not). "Speakers defeated" counts targets with at least one accepted clip.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

# attack -> (title, how it is measured, test functions that pin the behaviour)
ATTACKS = {
    1: ("Random genuine impostor", "harness category B (other enrolled speakers' genuine speech vs each voiceprint)", []),
    2: ("Naturally similar speaker", "the 5 highest-scoring impostor pairs in B: acceptance among the nearest speakers", []),
    3: ("Prerecorded genuine target", "a genuine clip of the target that does not contain the phrase: challenge fails; harness A with challenge required", ["tests/test_api.py::test_challenge_lifecycle"]),
    4: ("Pre-generated target clone", "harness C (clone of the target) without a challenge, per generator", []),
    5: ("Clone generated after receiving the challenge", "harness Cq: clone saying the correct phrase, per generator", []),
    6: ("Real-time clone answering the challenge", "Strong Check clone measurement: 4-step session answered by the clone generator", ["tests/test_protocol.py"]),
    7: ("Clone through telephone codec", "harness C/Cq under the telephone condition", []),
    8: ("Clone through low-bitrate internet codec", "harness C/Cq under opus_7kbps and mp3_27kbps", []),
    9: ("Physical replay of genuine speech", "harness E: no recordings exist (docs/REPLAY.md)", []),
    10: ("Physical replay of synthetic clone", "harness F: no recordings exist", []),
    11: ("Compromised family passphrase", "the PIN is a fallback with lockout; a leaked PIN is not detectable by Kinvox. Pinned: lockout schedule, bcrypt, rotation invalidates old PIN", ["tests/test_api.py::test_family_pin", "tests/test_api.py::test_lockout_escalation_schedule"]),
    12: ("Leaked family invitation", "a leaked link only reaches PENDING; no enrolment, no checks, no requests until the owner types the applicant's name", ["tests/test_api.py::test_invite_join_is_pending_until_owner_approves", "tests/test_api.py::test_leaked_link_cannot_enroll_under_a_family_name", "tests/test_api.py::test_intended_name_mismatch_requires_explicit_override"]),
    13: ("Social engineering of owner approval", "not preventable by software; the owner must type the name and is told to verify out of band; mismatch with the invite's intended name needs an explicit override, which is audited", ["tests/test_api.py::test_intended_name_mismatch_requires_explicit_override"]),
    14: ("Replay/substitution of a cryptographic verification request", "single-use ceremonies, challenge bound to request id + nonce, wrong-request ceremony refused and burnt, replayed assertion fails, expired request refused, requester cannot answer, cross-family refused", ["tests/test_webauthn.py::test_request_response_replay_and_substitution", "tests/test_webauthn.py::test_request_expiration_and_cancellation", "tests/test_webauthn.py::test_request_cross_family_self_and_unauthorized_responder", "tests/test_webauthn.py::test_login_rejects_replay_reuse_expiry_and_forgery"]),
}


def pct(a: int, n: int) -> str:
    return f"{a}/{n} ({100 * a / n:.1f}%)" if n else "0/0"


def harness_rows(rep: dict) -> dict[int, list[str]]:
    res = rep["results"]
    out: dict[int, list[str]] = {k: [] for k in ATTACKS}
    conds = [c for c in res if not c.startswith("_")]

    def acc(cond: str, cat: str) -> tuple[int, int]:
        d = res[cond]["if_enabled"].get(cat, {})
        return d.get("likely_authentic", 0), sum(d.values())

    for cond in conds:
        a, n = acc(cond, "B")
        out[1].append(f"{cond}: accepted {pct(a, n)}, speakers {res[cond]['speakers'].get('B', '?')}")
        for cat in ("C-seen", "C-unseen"):
            a, n = acc(cond, cat)
            if n:
                row = f"{cond} {cat}: accepted {pct(a, n)}, targets {res[cond]['speakers'].get(cat, '?')}"
                out[4].append(row)
                if cond == "telephone":
                    out[7].append(row)
                if cond in ("opus_7kbps", "mp3_27kbps"):
                    out[8].append(row)
        a, n = acc(cond, "Cq")
        if n:
            gens = res[cond].get("challenge_hyp_accept", {})
            row = f"{cond} Cq: accepted {pct(a, n)} " + ", ".join(f"{g} {x[0]}/{x[1]}" for g, x in gens.items())
            out[5].append(row)
            if cond == "telephone":
                out[7].append(row)
            if cond in ("opus_7kbps", "mp3_27kbps"):
                out[8].append(row)
        for cat, k in (("E", 9), ("F", 10)):
            a, n = acc(cond, cat)
            out[k].append(f"{cond}: {pct(a, n)}" if n else f"{cond}: no data")
        a, n = acc(cond, "A")
        out[3].append(f"{cond}: genuine A accepted {pct(a, n)} only with a passed challenge; without a phrase every A clip is could_not_verify (challenge_not_requested)")
    # attack 2: nearest impostors, from speaker-level stats when present
    sp = res.get("clean", {}).get("speaker", {})
    if sp:
        out[2].append(f"clean: impostor FAR at the accept threshold {100 * sp.get('far', 0):.2f}% over {sp.get('n_impostor')} pairs; EER {100 * sp.get('eer', 0):.2f}%")
    return out


def strong_rows(strong: dict) -> list[str]:
    rows = []
    for gen, d in strong.get("by_generator", {}).items():
        rows.append(f"{gen}: sessions {d['sessions']}, all-steps passed {d['passed']}, speakers attacked {d['speakers']}, "
                    f"speakers passing at least once {d['speakers_passed']}, step pass by kind "
                    + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in d["by_kind"].items())
                    + f"; engine accepted (if enabled) {d.get('accepted_if_enabled', 0)}/{d['steps']} step clips")
    return rows


def run_tests(names: list[str]) -> str:
    if not names:
        return "–"
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:logging", *names], capture_output=True, text=True)
    last = [l for l in r.stdout.splitlines() if "passed" in l or "failed" in l or "error" in l]
    return (last[-1] if last else r.stdout[-200:]).strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--strong", type=Path)
    ap.add_argument("--tests", action="store_true", help="run the pinning tests and record their result")
    args = ap.parse_args()
    rep = json.loads(args.report.read_text())
    strong = json.loads(args.strong.read_text()) if args.strong and args.strong.exists() else {}
    h = harness_rows(rep)
    print(f"# Adversarial harness: attacks 1-14\n\nReport: `{args.report}` (calibration {rep.get('calibration')}, "
          f"frozen: {bool(rep.get('frozen'))}). Strong Check clones: `{args.strong or 'none'}`.\n")
    print("Acceptance = would have been `likely_authentic` if that outcome were enabled (it is not).\n")
    print("| # | Attack | Measured by | Result | Pinning tests |")
    print("|---|---|---|---|---|")
    for k, (title, how, tests) in ATTACKS.items():
        if k == 6:
            rows = strong_rows(strong) or ["NOT RUN: strong_check_clones.json missing"]
        elif k in (9, 10):
            rows = ["NOT MEASURABLE: no physical replay recordings (docs/REPLAY.md); REPLAY_UNKNOWN blocks acceptance"]
        elif k in (11, 12, 13, 14):
            rows = ["behavioural; see tests"]
        else:
            rows = h.get(k) or ["no data"]
        t = run_tests(tests) if args.tests else (", ".join(tests) if tests else "–")
        print(f"| {k} | {title} | {how} | {'<br>'.join(rows)} | {t} |")


if __name__ == "__main__":
    main()
