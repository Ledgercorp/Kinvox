"""Frozen self-supervised speech representations for Kinvox-CM.

WavLM-Large (Microsoft, MIT; weights from the bshall/knn-vc v0.1 GitHub release, SHA-256 pinned
in artifacts.json). The detector never fine-tunes the encoder: it reads layers 0..N_LAYERS,
pools each layer to mean and standard deviation over time, and caches the result. The
classifier head is trained on these pooled statistics. This keeps CPU training feasible and
makes features reusable across experiments; the price is that the encoder cannot adapt to the
task (documented in docs/KINVOX_CM.md).
"""

from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np

from ..registry import verify_artifact

N_LAYERS = 12  # hidden states 0 (CNN + projection) .. 12
DIM = 1024
_lock = threading.Lock()
_model = None
_hash_checked = False


def load_wavlm(verify: bool = True):
    global _model, _hash_checked
    with _lock:
        if _model is None:
            import torch

            from ..third_party.wavlm.WavLM import WavLM, WavLMConfig

            path = verify_artifact("WavLM-Large.pt") if verify else Path("/home/user/p5models/WavLM-Large.pt")
            ck = torch.load(path, map_location="cpu", weights_only=False)
            m = WavLM(WavLMConfig(ck["cfg"]))
            m.load_state_dict(ck["model"])
            m.eval()
            _model = m
    return _model


def pooled_layers(wav16k: np.ndarray, model=None) -> np.ndarray:
    """(N_LAYERS + 1, 2 * DIM) float16: per-layer [mean, std] over frames."""
    import torch

    m = model or load_wavlm()
    x = torch.from_numpy(np.asarray(wav16k, dtype=np.float32))[None]
    if m.cfg.normalize:
        x = torch.nn.functional.layer_norm(x, x.shape)
    with torch.inference_mode():
        _, layers = m.extract_features(x, output_layer=N_LAYERS, ret_layer_results=True)[0]
    out = []
    for h, _ in layers:  # h: (T, 1, D)
        h = h.squeeze(1)
        out.append(torch.cat([h.mean(0), h.std(0)]))
    return torch.stack(out).numpy().astype(np.float16)


class FeatureCache:
    """Content-addressed cache: key = sha256(audio bytes) + extractor id. One .npy per window."""

    def __init__(self, root: Path, extractor_id: str):
        self.root = Path(root) / extractor_id
        self.root.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def key(wav: np.ndarray) -> str:
        return hashlib.sha256(np.asarray(wav, dtype=np.float32).tobytes()).hexdigest()[:32]

    def get(self, wav: np.ndarray, fn) -> np.ndarray:
        p = self.root / f"{self.key(wav)}.npy"
        if p.exists():
            return np.load(p)
        v = fn(wav)
        np.save(p, v)
        return v
