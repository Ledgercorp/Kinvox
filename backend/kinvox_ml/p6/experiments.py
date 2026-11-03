"""Phase 6 development experiments (heads on cached features).

    python -m kinvox_ml.p6.experiments matrix      # backbone x mode x data track -> docs/eval/phase6/dev_matrix.json
    python -m kinvox_ml.p6.experiments loco <backbone> <mode>   # leave-one-corpus-out
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from ..registry import BACKEND
from . import champion6
from .bank6 import Bank6
from .eval6 import evaluate_head
from .heads import RUNS6, train_head

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"
BACKBONES = ("whisper", "hubert", "wavlm")
MODES = ("plain", "balanced", "dann", "groupdro")                                   # both data tracks
MODES_COUNTERFACTUAL = ("proj_dann", "matched", "matched_plus", "matched_proj_dann")   # commercial track (matched bank is commercial-safe)
TRACKS = {"commercial": ["true"], "research": ["true", "unknown", "false"]}


def _load(backbone: str):
    banks, feats = {}, {}
    for n in ("train", "calib", "deveval", "replay", "matched"):
        p = BACKEND / "p6_cache" / f"bank_{n}" / f"feat_{backbone}.npy"
        if p.exists():
            banks[n] = Bank6(n)
            feats[n] = np.load(p, mmap_mode="r")
    return banks, feats


def run_one(backbone: str, mode: str, track: str, seed: int = 61, extra: dict | None = None, name: str | None = None) -> dict:
    banks, feats = _load(backbone)
    cfg = {"experiment_id": name or f"{backbone}-{mode}-{track}-s{seed}", "backbone": backbone, "mode": mode, "seed": seed,
           "commercial_states": TRACKS[track], "max_epochs": 40, "patience": 6, "lr": 1e-3, "weight_decay": 0.01, "batch_size": 64, **(extra or {})}
    extra = [(banks["matched"], feats["matched"])] if mode.startswith("matched") else None
    if mode.startswith("matched") and "matched" not in banks:
        raise SystemExit("matched bank features missing for " + backbone)
    out, model = train_head(banks["train"], feats["train"], cfg, extra=extra)
    exp = json.loads((out / "experiment.json").read_text())
    res = evaluate_head(model, exp, banks, feats)
    (out / "dev_eval.json").write_text(json.dumps(res, indent=1, default=float))
    return {"run": str(out.relative_to(BACKEND)), "experiment": {k: exp[k] for k in ("experiment_id", "backbone", "mode", "training_commercial_safe",
            "train_windows", "best_epoch", "checkpoint_hash", "parameters", "runtime_seconds", "trained_generators", "trained_bonafide_corpora")}, "dev": res}


def matrix(backbones=BACKBONES) -> Path:
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "dev_matrix.json"
    rows = json.loads(out.read_text()) if out.exists() else []
    done = {r["experiment"]["experiment_id"] for r in rows}
    for bb in backbones:
        if not all((BACKEND / "p6_cache" / f"bank_{b}" / f"feat_{bb}.npy").exists() for b in ("train", "calib")):
            print(bb, "features not ready, skipped", flush=True)
            continue
        plan = [(t, m) for t in TRACKS for m in MODES] + [("commercial", m) for m in MODES_COUNTERFACTUAL]
        for track, mode in plan:
            if True:
                eid = f"{bb}-{mode}-{track}-s61"
                if eid in done:
                    continue
                if mode in MODES_COUNTERFACTUAL and not (BACKEND / "p6_cache" / "bank_matched" / f"feat_{bb}.npy").exists():
                    print(eid, "skipped: matched features missing", flush=True)
                    continue
                r = run_one(bb, mode, track)
                rows.append(r)
                out.write_text(json.dumps(rows, indent=1, default=float))
                m = r["dev"]["dev_metrics"]
                print(eid, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items() if k != "unseen_families"}, flush=True)
    return out


def reeval(backbones=BACKBONES) -> Path:
    """Re-score every existing run's checkpoint with the current eval6 (no retraining): used when a
    diagnostic changes (single-round -> INLP corpus dependence) or when a new bank (dev-eval,
    replay) becomes available. Rewrites the run's dev_eval.json and its dev_matrix.json row."""
    from .heads import load_head

    out = DOCS / "dev_matrix.json"
    rows = json.loads(out.read_text()) if out.exists() else []
    by = {r["experiment"]["experiment_id"]: r for r in rows}
    for bb in backbones:
        banks, feats = _load(bb)
        if "train" not in banks or "calib" not in banks:
            continue
        for rd in sorted(RUNS6.glob(f"{bb}-*")):
            ep = rd / "experiment.json"
            if not ep.exists() or not (rd / "checkpoint.pt").exists():
                continue
            exp = json.loads(ep.read_text())
            model = load_head(rd, feats["calib"].shape[1:])
            res = evaluate_head(model, exp, banks, feats)
            (rd / "dev_eval.json").write_text(json.dumps(res, indent=1, default=float))
            rec = {"run": str(rd.relative_to(BACKEND)), "experiment": {k: exp.get(k) for k in ("experiment_id", "backbone", "mode", "training_commercial_safe",
                   "train_windows", "best_epoch", "checkpoint_hash", "parameters", "runtime_seconds", "trained_generators", "trained_bonafide_corpora", "bottleneck")},
                   "dev": res, "reevaluated_with_banks": sorted(banks)}
            by[exp["experiment_id"]] = rec
            print("reeval", exp["experiment_id"], {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res["dev_metrics"].items() if k != "unseen_families"},
                  "dep", res.get("corpus_dependence", {}).get("ratio"), flush=True)
    out.write_text(json.dumps(list(by.values()), indent=1, default=float))
    return out


def loco(backbone: str, mode: str) -> Path:
    """Leave one genuine corpus out of TRAINING (the head never sees that corpus's bona fide audio),
    then measure that corpus's bona fide rejection on calib-a against the in-domain run."""
    base = run_one(backbone, mode, "commercial", name=f"{backbone}-{mode}-commercial-loco-none")
    res = {"backbone": backbone, "mode": mode, "in_domain": base["dev"]["bonafide_rejection_by_corpus"], "held_out": {}}
    for c in ("vctk56", "librispeech", "speech_commands", "audiomnist"):
        r = run_one(backbone, mode, "commercial", extra={"exclude_corpora": [c]}, name=f"{backbone}-{mode}-commercial-loco-{c}")
        res["held_out"][c] = {"bonafide_rejection_when_held_out": r["dev"]["bonafide_rejection_by_corpus"].get(c),
                              "bonafide_rejection_in_domain": base["dev"]["bonafide_rejection_by_corpus"].get(c),
                              "eer_calib_a": r["dev"]["eer_calib_a"], "unseen_family_acceptance": r["dev"]["dev_metrics"]["unseen_family_acceptance"]}
        print(c, res["held_out"][c], flush=True)
    out = DOCS / f"loco_{backbone}_{mode}.json"
    out.write_text(json.dumps(res, indent=1, default=float))
    return out


def independence(run_a: str, run_b: str) -> Path:
    """K1 (development): of the spoof windows detector A misses at its 5 % calib-b threshold
    (calib-a + dev-eval), the fraction detector B catches at its own threshold."""
    from .eval6 import threshold
    from .heads import load_head, score

    out = {}
    sc = {}
    for tag, rd in (("a", run_a), ("b", run_b)):
        exp = json.loads((BACKEND / rd / "experiment.json").read_text())
        banks, feats = _load(exp["backbone"])
        m = load_head(BACKEND / rd, feats["calib"].shape[1:])
        cb = banks["calib"]
        s = score(m, feats["calib"])
        sub = np.array([r["sub_split"] for r in cb.index])
        y = np.array([r["label"] != "bonafide" for r in cb.index])
        thr = threshold(s[(sub == "calib-b") & ~y])
        d = score(m, feats["deveval"]) if "deveval" in feats else np.zeros(0)
        sc[tag] = {"flag": np.r_[s[(sub == "calib-a") & y], d] >= thr, "run": rd, "backbone": exp["backbone"], "mode": exp["mode"]}
    miss_a = ~sc["a"]["flag"]
    caught = int((miss_a & sc["b"]["flag"]).sum())
    both = int((miss_a & ~sc["b"]["flag"]).sum())
    out = {"a": {k: v for k, v in sc["a"].items() if k != "flag"}, "b": {k: v for k, v in sc["b"].items() if k != "flag"},
           "spoof_windows": int(len(miss_a)), "misses_a": int(miss_a.sum()), "caught_by_b": caught, "missed_by_both": both,
           "fraction_caught": caught / max(1, int(miss_a.sum())), "K1_met": bool(miss_a.sum() >= 200 and caught / max(1, int(miss_a.sum())) >= 0.5),
           "K1_sufficient": bool(miss_a.sum() >= 200)}
    p = DOCS / "independence.json"
    p.write_text(json.dumps(out, indent=1, default=float))
    return p


if __name__ == "__main__":
    if sys.argv[1] == "matrix":
        print(matrix(tuple(sys.argv[2:]) or BACKBONES))
    elif sys.argv[1] == "reeval":
        print(reeval(tuple(sys.argv[2:]) or BACKBONES))
    elif sys.argv[1] == "independence":
        print(independence(sys.argv[2], sys.argv[3]))
    elif sys.argv[1] == "loco":
        print(loco(sys.argv[2], sys.argv[3]))
