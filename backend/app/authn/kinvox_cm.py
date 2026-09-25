"""Kinvox-CM as an app detector (research adapter, off by default).

Loads a frozen champion bundle (backend/kinvox_ml/champion/bundle.json): each Kinvox-CM
detector through the hash-checked runtime loader, the fusion parameters, and tau_cm. `score()`
returns the fused P(spoof) with the bundle's own decision threshold in `detail`.

It is loaded with load_kinvox_cm() only; it is not registered in antispoof.load_detector, not in
any default detector list and has no entry in app/authn/calibration.json, so it cannot enable
"likely authentic". Any load failure (missing bundle, missing or altered
checkpoint, missing WavLM weights) yields an UnavailableDetector: fail closed.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

from .antispoof import Lineage, SpoofResult

DEFAULT_BUNDLE = Path(__file__).resolve().parents[2] / "kinvox_ml" / "champion" / "bundle.json"


class KinvoxCMDetector:
    version = "kinvox-cm-v1"

    def __init__(self, bundle_path: str | Path | None = None, threads: int = 2) -> None:
        import torch

        from kinvox_ml.audio import trim_silence, windows
        from kinvox_ml.fusion.fuse import Fusion
        from kinvox_ml.registry import BACKEND
        from kinvox_ml.runtime import load_run

        torch.set_num_threads(threads)
        self._torch, self._trim, self._windows = torch, trim_silence, windows
        path = Path(bundle_path or DEFAULT_BUNDLE)
        self.bundle = json.loads(path.read_text())
        self.name = "kinvox-cm"
        self.hash = self.bundle.get("bundle_id")
        self.available = True
        self.fusion = Fusion(**self.bundle["fusion"])
        self.tau_cm = float(self.bundle["thresholds"]["tau_cm"])
        self.models = {}
        for n, d in self.bundle["detectors"].items():
            if d.get("kind") != "kinvox-cm":
                raise ValueError(f"bundle detector {n} is not a Kinvox-CM run; the adapter only loads Kinvox-CM models")
            model, exp = load_run(BACKEND / d["run"])
            if exp["checkpoint_hash"] != d["checkpoint_hash"]:
                raise ValueError(f"{n}: run checkpoint differs from the bundle")
            self.models[n] = (exp["architecture"], model)
        if any(a == "sslhead" for a, _ in self.models.values()):
            from kinvox_ml.features.ssl import load_wavlm

            self._wavlm = load_wavlm()  # hash-verified
        reps = sorted({d["model_family"]["representation_family"] for d in self.bundle["detectors"].values()})
        self.lineage = Lineage("kinvox-cm", "+".join(reps), "kinvox-p5")
        self._lock = threading.Lock()

    def _detector_logit(self, arch: str, model, wins: list[np.ndarray]) -> float:
        torch = self._torch
        if arch == "sslhead":
            from kinvox_ml.features.ssl import pooled_layers

            feats = np.stack([pooled_layers(w, self._wavlm) for w in wins]).astype(np.float32)
            out = model(torch.from_numpy(feats))
        else:
            n = max(len(w) for w in wins)
            x = np.zeros((len(wins), n), np.float32)
            for i, w in enumerate(wins):
                x[i, : len(w)] = w
            out = model(torch.from_numpy(x), torch.tensor([len(w) for w in wins]))
        return float(out.mean())

    def score(self, wav16k: np.ndarray) -> SpoofResult:
        wav = self._trim(np.asarray(wav16k, np.float32))
        wins = self._windows(wav)
        if not wins:
            return SpoofResult(available=True, detail="too short for Kinvox-CM (needs >= 2 s of speech)")
        with self._lock, self._torch.inference_mode():
            scores = {n: self._detector_logit(a, m, wins) for n, (a, m) in self.models.items()}
        z = self.fusion.logit(scores)
        return SpoofResult(available=True, probability=float(1 / (1 + np.exp(-z))), windows=len(wins),
                           detail=json.dumps({"fused_logit": round(z, 4), "tau_cm": round(self.tau_cm, 4),
                                              "flagged": z >= self.tau_cm, "detectors": {k: round(v, 4) for k, v in scores.items()}}))


def load_kinvox_cm(bundle_path: str | Path | None = None, threads: int = 2):
    """Fail-closed loader. Deliberately not registered in antispoof.load_detector: that file is
    part of the Phase 4 frozen policy fingerprint (app/authn/freeze.py), and editing it would
    turn the Phase 4 final evaluation into development data."""
    from .antispoof import UnavailableDetector

    try:
        return KinvoxCMDetector(bundle_path, threads)
    except Exception as exc:  # missing bundle / checkpoint / hash mismatch / WavLM weights
        return UnavailableDetector(f"kinvox-cm failed to load: {exc}", name="kinvox-cm")
