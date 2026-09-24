"""Tandem detection cost function (min t-DCF), ASVspoof methodology.

Implemented from the published definition (Kinnunen et al., "t-DCF: a detection cost function
for the tandem assessment of spoofing countermeasures and automatic speaker verification",
Odyssey 2018; revised form used by ASVspoof 2019/2021) rather than copied from the
consortium's evaluation package, whose licence is not stated. Cost model: ASVspoof 2019/2021
LA defaults. The ASV system here is Kinvox's own speaker verifier, so the number describes the
Kinvox tandem, not a challenge submission.
"""

import numpy as np

COST_MODEL_2019 = {"Ptar": 0.9405, "Pnon": 0.0095, "Pspoof": 0.05, "Cmiss": 1.0, "Cfa": 10.0, "Cfa_spoof": 10.0}


def det_curve(target: np.ndarray, nontarget: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    scores = np.concatenate([target, nontarget])
    labels = np.concatenate([np.ones(len(target)), np.zeros(len(nontarget))])
    order = np.argsort(scores, kind="mergesort")
    labels = labels[order]
    tar_cum = np.cumsum(labels)
    non_cum = np.arange(1, len(labels) + 1) - tar_cum
    frr = np.concatenate([[0.0], tar_cum / len(target)])
    far = np.concatenate([[1.0], 1 - non_cum / len(nontarget)])
    thresholds = np.concatenate([[scores[order][0] - 1e-3], scores[order]])
    return frr, far, thresholds


def eer(target, nontarget) -> tuple[float, float]:
    frr, far, thr = det_curve(np.asarray(target, float), np.asarray(nontarget, float))
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(thr[i])


def asv_error_rates(tar_asv, non_asv, spoof_asv, threshold: float) -> tuple[float, float, float]:
    tar_asv, non_asv, spoof_asv = (np.asarray(x, float) for x in (tar_asv, non_asv, spoof_asv))
    pfa = float(np.mean(non_asv >= threshold)) if len(non_asv) else 0.0
    pmiss = float(np.mean(tar_asv < threshold)) if len(tar_asv) else 0.0
    pfa_spoof = float(np.mean(spoof_asv >= threshold)) if len(spoof_asv) else 0.0
    return pfa, pmiss, pfa_spoof


def min_tdcf(bona_cm, spoof_cm, pfa_asv: float, pmiss_asv: float, pfa_spoof_asv: float, cost=COST_MODEL_2019) -> tuple[float, float]:
    """Normalised min t-DCF over CM thresholds. CM scores: higher = more bona fide.

    Returns (min normalised t-DCF, CM threshold at which it occurs). 1.0 means the CM is
    useless; 0 means perfect.
    """
    c = cost
    bona_cm, spoof_cm = np.asarray(bona_cm, float), np.asarray(spoof_cm, float)
    pmiss_cm, pfa_cm, thr = det_curve(bona_cm, spoof_cm)
    # Revised t-DCF (ASVspoof 2019/2021): constants that depend on the ASV operating point.
    c0 = c["Ptar"] * c["Cmiss"] * pmiss_asv + c["Pnon"] * c["Cfa"] * pfa_asv
    c1 = c["Ptar"] * c["Cmiss"] - (c["Ptar"] * c["Cmiss"] * pmiss_asv + c["Pnon"] * c["Cfa"] * pfa_asv)
    c2 = c["Pspoof"] * c["Cfa_spoof"] * pfa_spoof_asv
    tdcf = c0 + c1 * pmiss_cm + c2 * pfa_cm
    default = c0 + min(c1, c2)  # cost of the trivial CM (accept-all or reject-all)
    if default <= 0:
        return float("nan"), float("nan")
    norm = tdcf / default
    i = int(np.argmin(norm))
    return float(norm[i]), float(thr[i])
