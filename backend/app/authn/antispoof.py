"""Synthetic-speech (spoof) detectors behind one interface, so several can run
side by side and the engine can combine them.

Implementations:
  AasistDetector("aasist")    official clovaai checkpoint, ASVspoof 2019 LA (baseline)
  AasistDetector("aasist-l")  lightweight variant, same training data (NOT independent)
  FakeDetector                deterministic stand-in for tests
  UnavailableDetector         placeholder that fails closed

The wav2vec2-XLSR + AASIST detector (Tak et al. 2022) is the intended stronger
detector; its artifacts could not be obtained in the build environment. See
docs/ANTISPOOF.md.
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


@dataclass(frozen=True)
class Lineage:
    """Where a detector comes from. Two detectors with the same training_dataset_family
    or representation_family are correlated and never count as independent evidence."""

    model_family: str  # e.g. "aasist"
    representation_family: str  # e.g. "raw-waveform-sinc", "ssl-wav2vec2", "lfcc"
    training_dataset_family: str  # e.g. "asvspoof2019-la"

    def independent_of(self, other: "Lineage") -> bool:
        return self.representation_family != other.representation_family and self.training_dataset_family != other.training_dataset_family


class SpoofDetector(Protocol):
    name: str  # detector_id
    version: str | None
    hash: str | None
    available: bool
    lineage: Lineage

    def score(self, wav16k: np.ndarray) -> SpoofResult: ...


AntiSpoofDetector = SpoofDetector  # Phase 2 name


class UnavailableDetector:
    """Used when a detector could not be loaded. The engine fails closed on this."""

    version = None
    hash = None
    available = False
    lineage = Lineage("unavailable", "unavailable", "unavailable")

    def __init__(self, reason: str, name: str = "unavailable") -> None:
        self.reason = reason
        self.name = name

    def score(self, wav16k: np.ndarray) -> SpoofResult:
        return SpoofResult(available=False, detail=self.reason)


class FakeDetector:
    """Deterministic stand-in for tests. `fn` maps a clip to a spoof probability."""

    version = "test"
    hash = "fake"
    available = True

    def __init__(self, fn: Callable[[np.ndarray], float] = lambda wav: 0.02, name: str = "fake-antispoof",
                 lineage: Lineage | None = None) -> None:
        self.fn = fn
        self.name = name
        self.lineage = lineage or Lineage("fake", "fake", "fake")

    def score(self, wav16k: np.ndarray) -> SpoofResult:
        p = float(self.fn(wav16k))
        return SpoofResult(available=True, probability=p, max_window=p, windows=1)


AASIST_CONFIGS = {
    "aasist": {
        "architecture": "AASIST",
        "nb_samp": 64600,
        "first_conv": 128,
        "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
        "gat_dims": [64, 32],
        "pool_ratios": [0.5, 0.7, 0.5, 0.5],
        "temperatures": [2.0, 2.0, 100.0, 100.0],
    },
    "aasist-l": {
        "architecture": "AASIST",
        "nb_samp": 64600,
        "first_conv": 128,
        "filts": [70, [1, 32], [32, 32], [32, 24], [24, 24]],
        "gat_dims": [24, 32],
        "pool_ratios": [0.4, 0.5, 0.7, 0.5],
        "temperatures": [2.0, 2.0, 100.0, 100.0],
    },
}


class AasistDetector:
    """AASIST over fixed 64600-sample (~4 s) windows of raw 16 kHz audio.

    Input must NOT be silence-trimmed: on our data, trimming made the model
    call most genuine speech spoofed (see docs/ANTISPOOF.md). Windows are run
    one at a time; batching many windows exhausted 14 GB of RAM in testing.
    """

    available = True
    WINDOW = 64600
    HOP = 32000
    MAX_WINDOWS = 8

    def __init__(self, variant: str = "aasist", weights_path: str | Path | None = None, threads: int = 4) -> None:
        import torch

        from .aasist.model import Model
        from .registry import artifact

        if variant not in AASIST_CONFIGS:
            raise ValueError(f"unknown AASIST variant {variant!r}")
        self.variant = variant
        self.artifact = artifact(variant)
        self.name = f"{variant}-asvspoof2019la@{self.artifact.version[:7]}"
        self.version = self.artifact.version
        # Both variants: same architecture family, raw-waveform front-end, same training data.
        self.lineage = Lineage("aasist", "raw-waveform-sinc", "asvspoof2019-la")
        path = Path(weights_path) if weights_path else self.artifact.path
        self.hash = self.artifact.verify(path)  # missing or tampered weights raise here
        torch.set_num_threads(threads)
        self._torch = torch
        self._model = Model(json.loads(json.dumps(AASIST_CONFIGS[variant])))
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


def load_detector(kind: str, weights_path: str | None = None, threads: int = 4) -> SpoofDetector:
    """Load one detector by kind. Any failure returns an UnavailableDetector (fail closed)."""
    if kind == "fake" or kind.startswith("fake:"):  # "fake:aasist" names the fake so calibration keys match
        return FakeDetector(name=kind.split(":", 1)[1] if ":" in kind else "fake-antispoof")
    if kind == "none":
        return UnavailableDetector("anti-spoof detector disabled by configuration", name="none")
    if kind in AASIST_CONFIGS:
        try:
            return AasistDetector(kind, weights_path, threads)
        except Exception as exc:  # missing file, bad checksum, torch error
            return UnavailableDetector(f"{kind} failed to load: {exc}", name=kind)
    return UnavailableDetector(f"unknown detector kind {kind!r}", name=kind)


def load_detectors(kinds: list[str], threads: int = 4) -> list[SpoofDetector]:
    return [load_detector(k.strip(), None, threads) for k in kinds if k.strip()]
