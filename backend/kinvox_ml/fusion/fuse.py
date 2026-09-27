"""Kinvox evidence fusion (research layer): interpretable, monotonic, missing-aware.

Model: logistic regression

    logit P(spoof) = b + sum_i [ w_i * z_i * present_i + m_i * (1 - present_i) ]

    z_i       detector i's spoof logit, standardised on the fitting data
    w_i >= 0  monotonic: a detector saying "more spoof" can never lower P(spoof)
    m_i       learned offset used when detector i did not run (missing is not "clear")

Fitted with L-BFGS-B under the w_i >= 0 bounds and an L2 penalty, on calib-b windows only
(never on data a detector trained on). Every weight is printed in the report so it is clear
which signals matter. Detectors known to be correlated (same lineage) are still fitted jointly;
the weights, not a vote count, decide their contribution.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy.optimize import minimize


@dataclass
class Fusion:
    names: list[str]
    mean: list[float]
    std: list[float]
    weights: list[float]
    missing_offsets: list[float]
    bias: float
    l2: float = 1e-2
    fitted_on: dict = field(default_factory=dict)

    def logit(self, scores: dict[str, float | None]) -> float:
        z = self.bias
        for i, n in enumerate(self.names):
            s = scores.get(n)
            if s is None or not np.isfinite(s):
                z += self.missing_offsets[i]
            else:
                z += self.weights[i] * (float(s) - self.mean[i]) / self.std[i]
        return float(z)

    def prob_spoof(self, scores: dict[str, float | None]) -> float:
        return float(1 / (1 + np.exp(-self.logit(scores))))

    def missing(self, scores: dict[str, float | None]) -> list[str]:
        return [n for n in self.names if scores.get(n) is None or not np.isfinite(scores.get(n))]

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=1)

    @staticmethod
    def from_json(s: str) -> "Fusion":
        return Fusion(**json.loads(s))


def fit(names: list[str], X: np.ndarray, y: np.ndarray, l2: float = 1e-2, missing_rate: float = 0.15, seed: int = 0,
        fitted_on: dict | None = None) -> Fusion:
    """X: (n, k) spoof logits (NaN = missing); y: 1 spoof / 0 bona fide. To learn the missing
    offsets, a copy of the data with each detector masked at `missing_rate` is appended."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    k = X.shape[1]
    mean = np.nanmean(X, 0)
    std = np.nanstd(X, 0) + 1e-6
    rng = np.random.default_rng(seed)
    mask = rng.random(X.shape) < missing_rate
    Xa = np.vstack([X, np.where(mask, np.nan, X)])
    ya = np.concatenate([y, y])
    Z = (Xa - mean) / std
    present = np.isfinite(Z)
    Z = np.where(present, Z, 0.0)
    pos = ya.mean()
    sw = np.where(ya == 1, 0.5 / max(pos, 1e-6), 0.5 / max(1 - pos, 1e-6))  # class-balanced

    def nll(theta):
        w, m, b = theta[:k], theta[k:2 * k], theta[-1]
        z = b + (Z * w).sum(1) + ((~present) * m).sum(1)
        p = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        loss = -(sw * (ya * np.log(p + 1e-12) + (1 - ya) * np.log(1 - p + 1e-12))).mean() + l2 * (w ** 2).sum()
        g = sw * (p - ya) / len(ya)
        grad = np.concatenate([(Z * g[:, None]).sum(0) + 2 * l2 * w, ((~present) * g[:, None]).sum(0), [g.sum()]])
        return loss, grad

    theta0 = np.concatenate([np.ones(k), np.zeros(k), [0.0]])
    bounds = [(0, None)] * k + [(None, None)] * k + [(None, None)]
    res = minimize(nll, theta0, jac=True, method="L-BFGS-B", bounds=bounds)
    th = res.x
    return Fusion(names, mean.tolist(), std.tolist(), th[:k].tolist(), th[k:2 * k].tolist(), float(th[-1]), l2, fitted_on or {})
