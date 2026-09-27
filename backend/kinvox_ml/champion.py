"""Champion / challenger registry for Kinvox-CM.

    champion/bundles/<bundle_id>.json   immutable: detectors (run id, checkpoint hash, config),
                                        fusion parameters, thresholds, speaker model, dev metrics
    champion/bundle.json                the current champion (a copy of one bundle)
    champion/history.json               append-only decisions: promoted / rejected, with reasons

Promotion rule (fixed before any model existed; all measured on calib-a with calib-b thresholds):
    PRIMARY   target-clone acceptance of the complete cascade on the CALIB cloning family
              (kNN-VC), all conditions pooled: must drop by at least 1 percentage point, or stay
              within 0.5 points while PRIMARY-2 improves by at least 2 points
    PRIMARY-2 worst-family spoof acceptance of the fused CM on calib-a (all CALIB families)
    GUARDS    genuine acceptance must not fall by more than 2 points on clean, 5 points on
              telephone, codec or noise groups; impostor acceptance must not rise above 1 %.
A bundle that fails a guard is rejected however good its primary metric is.
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

DIR = Path(__file__).resolve().parent / "champion"
BUNDLES = DIR / "bundles"
CURRENT = DIR / "bundle.json"
HISTORY = DIR / "history.json"


def bundle_id(b: dict) -> str:
    return hashlib.sha256(json.dumps({k: b.get(k) for k in ("detectors", "fusion", "thresholds", "speaker_model", "speaker_norm")}, sort_keys=True).encode()).hexdigest()[:12]


def save_bundle(b: dict) -> str:
    BUNDLES.mkdir(parents=True, exist_ok=True)
    bid = bundle_id(b)
    p = BUNDLES / f"{bid}.json"
    if not p.exists():  # never overwrite
        p.write_text(json.dumps({**b, "bundle_id": bid}, indent=1, default=float))
    return bid


def _m(b: dict, *path, default=None):
    x = b.get("dev_metrics", {})
    for k in path:
        if not isinstance(x, dict) or k not in x:
            return default
        x = x[k]
    return x


def compare(champ: dict | None, chal: dict) -> tuple[bool, list[str]]:
    reasons = []
    imp = _m(chal, "impostor_acceptance", default=0.0)
    if champ is None:  # absolute guards apply to the first champion too
        if imp > 0.01:
            return False, [f"guard: impostor acceptance {imp:.4f} > 0.01 (no champion yet)"]
        return True, ["first champion"]
    p_old, p_new = _m(champ, "knnvc_clone_acceptance"), _m(chal, "knnvc_clone_acceptance")
    w_old, w_new = _m(champ, "worst_family_acceptance"), _m(chal, "worst_family_acceptance")
    ok_primary = (p_new <= p_old - 0.01) or (abs(p_new - p_old) <= 0.005 and w_new <= w_old - 0.02)
    reasons.append(f"primary knnvc clone acceptance {p_old:.3f} -> {p_new:.3f}; worst family {w_old:.3f} -> {w_new:.3f}")
    guards = {"clean": 0.02, "telephone": 0.05, "codec": 0.05, "noise": 0.05}
    ok_guard = True
    for g, tol in guards.items():
        o, n = _m(champ, "genuine_acceptance", g), _m(chal, "genuine_acceptance", g)
        if o is not None and n is not None and n < o - tol:
            ok_guard = False
            reasons.append(f"guard: genuine {g} {o:.3f} -> {n:.3f} (tolerance {tol})")
    if imp > 0.01:
        ok_guard = False
        reasons.append(f"guard: impostor acceptance {imp:.4f} > 0.01")
    return ok_primary and ok_guard, reasons


def propose(chal: dict) -> tuple[bool, str, list[str]]:
    DIR.mkdir(parents=True, exist_ok=True)
    bid = save_bundle(chal)
    champ = json.loads(CURRENT.read_text()) if CURRENT.exists() else None
    ok, reasons = compare(champ, chal)
    hist = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
    hist.append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "challenger": bid,
                 "champion_before": champ.get("bundle_id") if champ else None, "promoted": ok, "reasons": reasons})
    HISTORY.write_text(json.dumps(hist, indent=1))
    if ok:
        CURRENT.write_text((BUNDLES / f"{bid}.json").read_text())
    return ok, bid, reasons


def void_current(reason: str) -> None:
    """Withdraw the current champion without deleting anything: the bundle file and its history
    entry stay; an explicit 'voided' entry is appended and the current pointer is cleared."""
    if not CURRENT.exists():
        return
    cur = json.loads(CURRENT.read_text())
    hist = json.loads(HISTORY.read_text()) if HISTORY.exists() else []
    hist.append({"at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "voided": cur.get("bundle_id"), "reason": reason})
    HISTORY.write_text(json.dumps(hist, indent=1))
    CURRENT.unlink()
