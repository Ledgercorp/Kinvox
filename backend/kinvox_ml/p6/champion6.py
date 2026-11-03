"""Phase 6 champion / challenger registry and PARETO promotion rule.

Fixed before any Phase 6 model was trained (commit history shows this file before any run in
runs_p6/). Phase 5 rejected AS-norm because one metric moved by 0.7 points while two others
improved a lot; Phase 6 compares on a vector of metrics instead.

Metrics (development, calib-a with calib-b thresholds; lower is better for all):
    unseen_family_acceptance   worst spoof acceptance over families the challenger never trained on
                               (CALIB families + DEV-EVAL families it did not see)
    worst_corpus_bonafide_rejection   worst per-corpus bona fide rejection (genuine corpora in calib-a)
    telephone_bonafide_rejection      bona fide rejection in the 'telephone' channel group
    corpus_probe_advantage     corpus-probe balanced accuracy minus chance on bona fide embeddings
                               (how much recording-corpus identity the representation carries)
    replay_bonafide_rejection_gap     |rejection(VOiCES replays) - rejection(VOiCES sources)| is recorded, not ranked

Promotion (PARETO with tolerance): the challenger must be within TOL of the champion on every
metric and better by at least MARGIN on at least one. Hard guards (absolute):
    worst_corpus_bonafide_rejection <= 0.20
    the commercial candidate must have training_commercial_safe == "true"
DUAL TRACKS (owner amendment, 2026-09-26, post-development and pre-final: see Amendment 2 of
docs/KINVOX_CM_SECURITY_BAR_PHASE6.md). A specification conflict was found after the development
matrix was read: this promotion rule has no mobile term, but the frozen bar's MB1 row already
required one, so the rule promoted a model (WavLM-Large) that the bar must fail. Rather than change
the rule retroactively or silently prefer a backbone, promotion now runs on two tracks with the
SAME metric vector, tolerances, margins and guards:
    research     no resource constraint. This is the original rule and the original history.json;
                 neither is rewritten. Answers "what security did Kinvox demonstrate at all?"
    deployment   identical, plus an eligibility gate: the challenger must be mobile-feasible under
                 MB1 (mobile_feasible=True, evidence in mobile_evidence). Answers "what fits on a
                 phone?"
No security threshold changed. A model may hold both titles. The two are frozen before any final
audio is scored, evaluated once on the same untouched final set, and reported separately: their
metrics are never combined and one track's success never compensates for the other's failure.

Research-track challengers (non-commercial training data) are recorded but can never become the
commercial champion.

Guard added 2026-09-26 (owner instruction) AFTER the Whisper and HuBERT-commercial matrices were
read and BEFORE any WavLM, HuBERT-research, projection or matched-domain result existed: a
challenger whose spoof separability depends on corpus identity is not promotable, whatever its EER.
Dependence is measured in eval6 ("corpus_dependence"): the (K-1) LDA corpus directions are
projected out of the detector embedding, a logistic spoof classifier is refitted on train-val, and
the calib-a EER is compared with the same refit on the intact embedding.
    GUARD_DEPENDENCE: eer_after_corpus_nulling <= 1.5 * eer_after_RANDOM_nulling  (else rejected)
The comparison is against nulling the same number of random directions (not the intact EER), so
collateral damage from removing directions in a low-dimensional embedding does not count as
corpus dependence. Refined 2026-09-26 on synthetic checks, before any real run was judged by it.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from ..registry import BACKEND

DIR = BACKEND / "kinvox_ml" / "champion_p6"
METRICS = ("unseen_family_acceptance", "worst_corpus_bonafide_rejection", "telephone_bonafide_rejection", "corpus_probe_advantage")
TOL = {"unseen_family_acceptance": 0.01, "worst_corpus_bonafide_rejection": 0.02, "telephone_bonafide_rejection": 0.02, "corpus_probe_advantage": 0.05}
MARGIN = {"unseen_family_acceptance": 0.01, "worst_corpus_bonafide_rejection": 0.02, "telephone_bonafide_rejection": 0.02, "corpus_probe_advantage": 0.05}
GUARD_WORST_CORPUS = 0.20
GUARD_DEPENDENCE = 1.5
TRACKS = ("research", "deployment")


def track_dir(track: str) -> Path:
    """research keeps the original paths (bundle.json / history.json: never rewritten)."""
    assert track in TRACKS, track
    return DIR if track == "research" else DIR / track


def bundle_id(b: dict) -> str:
    return hashlib.sha256(json.dumps({k: b.get(k) for k in ("detectors", "fusion", "thresholds", "speaker", "stream")}, sort_keys=True,
                                     default=str).encode()).hexdigest()[:12]


def compare(champ: dict | None, chal: dict, track: str = "research") -> tuple[bool, list[str]]:
    m = chal["dev_metrics"]
    reasons = []
    if chal.get("training_commercial_safe") != "true":
        return False, ["non-commercial training data: recorded, never a champion on either track"]
    if track == "deployment" and not chal.get("mobile_feasible"):
        ev = chal.get("mobile_evidence") or {}
        return False, [f"deployment track: not mobile-feasible under MB1 ({ev.get('reason', 'no mobile evidence')})"]
    if m["worst_corpus_bonafide_rejection"] > GUARD_WORST_CORPUS:
        return False, [f"guard: worst-corpus bona fide rejection {m['worst_corpus_bonafide_rejection']:.3f} > {GUARD_WORST_CORPUS}"]
    dep = chal.get("corpus_dependence") or {}
    if dep.get("eer_after") is not None:
        ref = dep.get("eer_after_random_null", dep.get("eer_before"))
        if dep["eer_after"] > GUARD_DEPENDENCE * max(ref, 1e-6):
            return False, [f"guard: spoof separability depends on corpus identity (EER {dep['eer_before']:.3f} -> {dep['eer_after']:.3f} after corpus nulling, "
                           f"vs {ref:.3f} after random nulling)"]
    if champ is None:
        return True, ["first Phase 6 champion"]
    c = champ["dev_metrics"]
    worse = [k for k in METRICS if m[k] > c[k] + TOL[k]]
    better = [k for k in METRICS if m[k] < c[k] - MARGIN[k]]
    reasons.append(" ; ".join(f"{k} {c[k]:.3f} -> {m[k]:.3f}" for k in METRICS))
    if worse:
        reasons.append("worse beyond tolerance on: " + ", ".join(worse))
    if not better:
        reasons.append("not better by the margin on any metric")
    return (not worse and bool(better)), reasons


def propose(chal: dict, track: str = "research") -> tuple[bool, str, list[str]]:
    d = track_dir(track)
    d.mkdir(parents=True, exist_ok=True)
    (DIR / "bundles").mkdir(parents=True, exist_ok=True)
    bid = bundle_id(chal)
    p = DIR / "bundles" / f"{bid}.json"
    if not p.exists():
        p.write_text(json.dumps({**chal, "bundle_id": bid}, indent=1, default=float))
    cur = d / "bundle.json"
    champ = json.loads(cur.read_text()) if cur.exists() else None
    ok, reasons = compare(champ, chal, track)
    hist_p = d / "history.json"
    hist = json.loads(hist_p.read_text()) if hist_p.exists() else []
    hist.append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "track": track, "challenger": bid, "name": chal.get("name"),
                 "champion_before": champ.get("bundle_id") if champ else None, "promoted": ok, "reasons": reasons})
    hist_p.write_text(json.dumps(hist, indent=1))
    if ok:
        cur.write_text(p.read_text())
    return ok, bid, reasons
