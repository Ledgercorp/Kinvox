"""Synthetic-speech (spoof) detection behind a replaceable interface.

Current implementation: AASIST (Jung et al., ICASSP 2022), the official
clovaai checkpoint trained on ASVspoof 2019 Logical Access. See
docs/ANTISPOOF.md for why this model, its input format and its limits.
"""

import json
import threading
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np


@dataclass
class SpoofResult:
    available: bool
    probability: float | None = None  # mean over windows of softmax P(spoof); NOT a calibrated probability
    max_window: float | None = None
    windows: int = 0
    detail: str | None = None

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("probability", "max_window"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 4)
        return d


class AntiSpoofDetector(Protocol):
    name: str
    hash: str | None
    available: bool

    def score(self, wav16k: np.ndarray) -> SpoofResult: ...


class UnavailableDetector:
    """Used when no detector could be loaded. The engine fails closed on this."""

    name = "unavailable"
    hash = None
    available = False

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def score(self, wav16k: np.ndarray) -> SpoofResult:
        return SpoofResult(available=False, detail=self.reason)


class FakeDetector:
    """Deterministic stand-in for tests. `fn` maps a clip to a spoof probability."""

    name = "fake-antispoof"
    hash = "fake"
    available = True

    def __init__(self, fn: Callable[[np.ndarray], float] = lambda wav: 0.02) -> None:
        self.fn = fn

    def score(self, wav16k: np.ndarray) -> SpoofResult:
        p = float(self.fn(wav16k))
        return SpoofResult(available=True, probability=p, max_window=p, windows=1)


AASIST_CONFIG = {
    "architecture": "AASIST",
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}


class AasistDetector:
    """AASIST over fixed 64600-sample (~4 s) windows of raw 16 kHz audio.

    Input must NOT be silence-trimmed: on our data, trimming made the model
    call most genuine speech spoofed (see docs/ANTISPOOF.md). Windows are run
    one at a time; batching many windows exhausted 14 GB of RAM in testing.
    """

    name = "aasist-asvspoof2019la@a04c986"
    available = True
    WINDOW = 64600
    HOP = 32000
    MAX_WINDOWS = 8

    def __init__(self, weights_path: str | Path | None = None, threads: int = 4) -> None:
        import torch

        from .aasist.model import Model
        from .registry import artifact

        self.artifact = artifact("aasist")
        path = Path(weights_path) if weights_path else self.artifact.path
        self.hash = self.artifact.verify(path)  # missing or tampered weights raise here
        torch.set_num_threads(threads)
        self._torch = torch
        self._model = Model(json.loads(json.dumps(AASIST_CONFIG)))
        self._model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self._model.eval()
        self._lock = threading.Lock()

    def _windows(self, wav: np.ndarray) -> list[np.ndarray]:
        n = self.WINDOW
        if len(wav) < n:  # upstream eval behaviour: repeat the clip to fill the window
            wav = np.tile(wav, n // max(len(wav), 1) + 1)
        starts = list(range(0, len(wav) - n + 1, self.HOP))
        if len(starts) > self.MAX_WINDOWS:
            starts = [starts[int(i)] for i in np.linspace(0, len(starts) - 1, self.MAX_WINDOWS)]
        return [wav[s : s + n] for s in starts]

    def score(self, wav16k: np.ndarray) -> SpoofResult:
        if len(wav16k) == 0:
            return SpoofResult(available=True, detail="empty")
        torch = self._torch
        probs = []
        with self._lock, torch.no_grad():
            for w in self._windows(wav16k.astype(np.float32)):
                _, logits = self._model(torch.from_numpy(w[None].copy()))
                probs.append(float(torch.softmax(logits, dim=1)[0, 0]))  # index 0 = spoof
        return SpoofResult(available=True, probability=float(np.mean(probs)), max_window=max(probs), windows=len(probs))


def load_detector(kind: str, weights_path: str | None, threads: int) -> AntiSpoofDetector:
    if kind == "fake":
        return FakeDetector()
    if kind == "none":
        return UnavailableDetector("anti-spoof detector disabled by configuration")
    try:
        return AasistDetector(weights_path or None, threads)
    except Exception as exc:  # missing file, bad checksum, torch error: fail closed
        return UnavailableDetector(f"AASIST failed to load: {exc}")
