"""Development triage report per backbone / training mode, for the champion decision.

    python -m kinvox_ml.p6.triage         # dev_matrix.json (+ champion_p6 cascade) -> docs/eval/phase6/triage.{json,md}

All development data (calib-a with calib-b thresholds, dev-eval families, train-val for the
dependence refit). Nothing final is read. One row per run with:
    unseen_family_acceptance          worst spoof acceptance over families not in training
    worst_corpus_bonafide_rejection   worst per-corpus genuine rejection (calib-a)
    corpus_probe_{backbone,projection,embedding}   balanced-accuracy advantage over chance
    construction_probe_embedding      constructed-vs-natural balanced-accuracy advantage
    corpus_dependence                 calib-a spoof EER after / before nulling the corpus subspace
    latency_ms / size_mb              from the backbone extraction record and mobile.json if present

The direction we want: spoof separability stays (dependence ratio near 1) while the corpus/
construction probe advantage falls. A run whose spoof separability collapses when corpus identity
is removed is flagged not-promotable regardless of its EER.
"""

from __future__ import annotations

import json
from pathlib import Path

from ..registry import BACKEND

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"
LAT = {"whisper": 0.11, "hubert": 0.18, "wavlm": 0.55}   # s / 2 s window, 4 threads (extraction logs)


def _adv(probe: dict | None) -> float | None:
    return None if not probe else probe.get("advantage")


def rows() -> list[dict]:
    matrix = json.loads((DOCS / "dev_matrix.json").read_text()) if (DOCS / "dev_matrix.json").exists() else []
    out = []
    for r in matrix:
        e, d = r["experiment"], r["dev"]
        dep = d.get("corpus_dependence") or {}
        m = d.get("dev_metrics", {})
        out.append({
            "run": e["experiment_id"], "backbone": e["backbone"], "mode": e["mode"],
            "commercial_safe": e.get("training_commercial_safe"), "bottleneck": e.get("bottleneck", 0),
            "eer_calib_a": round(d.get("eer_calib_a", float("nan")), 4),
            "unseen_family_acceptance": _round(m.get("unseen_family_acceptance")),
            "worst_corpus_bonafide_rejection": _round(m.get("worst_corpus_bonafide_rejection")),
            "corpus_probe_backbone": _adv(d.get("corpus_probe_backbone")),
            "corpus_probe_projection": _adv(d.get("corpus_probe_projection")),
            "corpus_probe_embedding": _adv(d.get("corpus_probe_embedding")),
            "corpus_probe_natural_backbone": _adv(d.get("corpus_probe_natural_backbone")),
            "corpus_probe_natural_projection": _adv(d.get("corpus_probe_natural_projection")),
            "corpus_probe_natural_embedding": _adv(d.get("corpus_probe_natural_embedding")),
            "construction_probe_embedding": _adv(d.get("construction_probe_embedding")),
            "dependence_eer_before": dep.get("eer_before"), "dependence_eer_after": dep.get("eer_after"),
            "dependence_eer_after_random_null": dep.get("eer_after_random_null"),
            "dependence_ratio_vs_random": dep.get("ratio_vs_random"), "dependence_rounds": dep.get("rounds"),
            "latency_ms_2s_4threads": round(1000 * LAT.get(e["backbone"], float("nan"))),
        })
    return out


def _round(x, n=4):
    return round(x, n) if isinstance(x, (int, float)) else x


def annotate(rows: list[dict]) -> list[dict]:
    from .champion6 import GUARD_DEPENDENCE, GUARD_WORST_CORPUS

    for r in rows:
        flags = []
        wc = r["worst_corpus_bonafide_rejection"]
        if isinstance(wc, (int, float)) and wc > GUARD_WORST_CORPUS:
            flags.append(f"worst-corpus rejection {wc:.2f} > {GUARD_WORST_CORPUS}")
        a, ref = r["dependence_eer_after"], r.get("dependence_eer_after_random_null") or r["dependence_eer_before"]
        if isinstance(a, (int, float)) and isinstance(ref, (int, float)) and a > GUARD_DEPENDENCE * max(ref, 1e-6):
            flags.append(f"spoof separability depends on corpus (EER {r['dependence_eer_before']:.2f}->{a:.2f} after corpus nulling vs {ref:.2f} after random nulling)")
        r["promotable"] = not flags and r["commercial_safe"] == "true"
        r["flags"] = flags
    return rows


def markdown(rows: list[dict]) -> str:
    hdr = ["run", "eer_calib_a", "unseen_family_acceptance", "worst_corpus_bonafide_rejection",
           "corpus_probe_backbone", "corpus_probe_projection", "corpus_probe_embedding",
           "corpus_probe_natural_backbone", "corpus_probe_natural_projection", "corpus_probe_natural_embedding",
           "construction_probe_embedding", "dependence_ratio_vs_random", "latency_ms_2s_4threads", "promotable"]
    lines = ["# Phase 6 development triage", "",
             "Development data only (calib-a / dev-eval / train-val). Probe values are balanced-accuracy"
             " advantage over chance; dependence_ratio_vs_random = calib-a spoof EER after INLP-nulling the corpus"
             " subspace / EER after nulling the same number of random directions (near 1 = the spoof cue"
             " does not route through corpus identity; > 1.5 = guard fires).", "",
             "| " + " | ".join(hdr) + " |", "|" + "|".join(["---"] * len(hdr)) + "|"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(h) if r.get(h) is not None else "-") for h in hdr) + " |")
    flagged = [r for r in rows if r.get("flags")]
    if flagged:
        lines += ["", "## Not promotable", ""]
        for r in flagged:
            lines.append(f"- **{r['run']}**: " + "; ".join(r["flags"]))
    return "\n".join(lines) + "\n"


def build() -> Path:
    rs = annotate(rows())
    DOCS.mkdir(parents=True, exist_ok=True)
    (DOCS / "triage.json").write_text(json.dumps(rs, indent=1, default=float))
    (DOCS / "triage.md").write_text(markdown(rs))
    return DOCS / "triage.md"


if __name__ == "__main__":
    print(build())
