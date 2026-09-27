"""Kinvox-CM evaluation metrics. All code written for Kinvox (no ASVspoof metric code copied).

Conventions: CM scores are "spoof" logits (higher = more likely spoof); a clip is ACCEPTED as
bona fide when its score is below the threshold.
"""

from __future__ import annotations

import math
from collections import defaultdict

import numpy as np

from ..training.run import eer  # noqa: F401  (re-exported)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {"k": int(k), "n": int(n), "rate": (k / n if n else float("nan")), "ci95": [lo, hi]}


def threshold_at_bpcer(bona_scores: np.ndarray, bpcer: float) -> float:
    """Spoof-score threshold that flags at most `bpcer` of bona fide clips (bona fide
    presentation classification error rate)."""
    s = np.sort(np.asarray(bona_scores, float))
    if len(s) == 0:
        return float("inf")
    return float(np.quantile(s, 1 - bpcer, method="higher"))


def speaker_compromise(accepted: np.ndarray, speakers: list[str], n_boot: int = 2000, seed: int = 0) -> dict:
    """Clip-level acceptance, speakers attacked, speakers defeated at least once, and a speaker-
    cluster bootstrap interval for both the clip-level rate and the defeated-speaker fraction."""
    by = defaultdict(list)
    for a, s in zip(accepted, speakers):
        by[s].append(bool(a))
    spk = sorted(by)
    if not spk:
        return {"clips": 0, "speakers_attacked": 0}
    acc = np.array([sum(by[s]) for s in spk], float)
    tot = np.array([len(by[s]) for s in spk], float)
    defeated = (acc > 0).astype(float)
    rng = np.random.default_rng(seed)
    clip_rates, def_rates = [], []
    for _ in range(n_boot):
        pick = rng.integers(0, len(spk), len(spk))
        clip_rates.append(acc[pick].sum() / tot[pick].sum())
        def_rates.append(defeated[pick].mean())
    return {
        "clips": int(tot.sum()), "clips_per_speaker": round(float(tot.mean()), 2),
        "clip_acceptance": rate(int(acc.sum()), int(tot.sum())),
        "clip_acceptance_speaker_bootstrap95": [float(np.percentile(clip_rates, 2.5)), float(np.percentile(clip_rates, 97.5))],
        "speakers_attacked": len(spk), "speakers_defeated_at_least_once": int(defeated.sum()),
        "fraction_defeated": float(defeated.mean()),
        "fraction_defeated_bootstrap95": [float(np.percentile(def_rates, 2.5)), float(np.percentile(def_rates, 97.5))],
    }


def correlation(a_scores: np.ndarray, b_scores: np.ndarray, labels: np.ndarray, thr_a: float, thr_b: float) -> dict:
    """Error overlap between two detectors on the same windows. labels: 1 spoof, 0 bona fide."""
    from scipy.stats import pearsonr, spearmanr

    a_flag, b_flag = a_scores >= thr_a, b_scores >= thr_b
    sp, bf = labels == 1, labels == 0
    a_miss, b_miss = sp & ~a_flag, sp & ~b_flag  # spoof accepted
    a_fr, b_fr = bf & a_flag, bf & b_flag  # bona fide rejected
    both_miss = int((a_miss & b_miss).sum())
    out = {
        "n_spoof": int(sp.sum()), "n_bonafide": int(bf.sum()),
        "agreement": float((a_flag == b_flag).mean()),
        "spoof_missed_a": int(a_miss.sum()), "spoof_missed_b": int(b_miss.sum()), "spoof_missed_both": both_miss,
        "false_accept_overlap_jaccard": both_miss / max(1, int((a_miss | b_miss).sum())),
        "b_catches_when_a_misses": (1 - both_miss / int(a_miss.sum())) if a_miss.sum() else float("nan"),
        "a_catches_when_b_misses": (1 - both_miss / int(b_miss.sum())) if b_miss.sum() else float("nan"),
        "bonafide_rejected_both": int((a_fr & b_fr).sum()),
        "false_reject_overlap_jaccard": int((a_fr & b_fr).sum()) / max(1, int((a_fr | b_fr).sum())),
    }
    if sp.sum() > 2:
        out["spoof_score_pearson"] = float(pearsonr(a_scores[sp], b_scores[sp])[0])
        out["spoof_score_spearman"] = float(spearmanr(a_scores[sp], b_scores[sp])[0])
    if bf.sum() > 2:
        out["bonafide_score_spearman"] = float(spearmanr(a_scores[bf], b_scores[bf])[0])
    return out
