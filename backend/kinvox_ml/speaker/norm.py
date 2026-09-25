"""Adaptive symmetric score normalisation (AS-norm) for speaker cosine scores.

    s' = 0.5 * [ (s - mu_e) / sd_e + (s - mu_t) / sd_t ]

mu_e, sd_e: mean and std of the top-k cosine scores of the enrolment vector against a cohort;
mu_t, sd_t: the same for the test embedding. It makes one threshold mean roughly the same
impostor rate for every enrolled speaker, which raw cosine does not (docs/EVALUATION_PHASE5.md).

The cohort is the TRAIN speakers' enrolment vectors (bank_train/enroll_<model>.json): never a
CALIB or FINAL speaker, so normalising can not leak evaluation speakers into the threshold.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

TOP_K = 20


def load_cohort(path: Path) -> tuple[np.ndarray, str]:
    raw = Path(path).read_bytes()
    vecs = np.stack([np.array(v["vector"], np.float32) for _, v in sorted(json.loads(raw).items())])
    return vecs / np.linalg.norm(vecs, axis=1, keepdims=True), hashlib.sha256(raw).hexdigest()


def _stats(x: np.ndarray, cohort: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)
    s = np.sort(x @ cohort.T, axis=1)[:, -k:]
    return s.mean(1), s.std(1) + 1e-6


def asnorm(raw: np.ndarray, e_test: np.ndarray, e_enrol: np.ndarray, cohort: np.ndarray, k: int = TOP_K) -> np.ndarray:
    """raw: (n,) cosine scores; e_test, e_enrol: (n, d) the embeddings behind each score."""
    k = min(k, len(cohort))
    mt, st = _stats(e_test, cohort, k)
    me, se = _stats(e_enrol, cohort, k)
    return 0.5 * ((raw - me) / se + (raw - mt) / st)
