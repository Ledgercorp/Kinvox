"""Speaker embedding + matching.

The embedder is behind a small interface so the model can be swapped
(e.g. SpeechBrain ECAPA-TDNN) without touching the API layer.
"""

import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from .config import get_settings


@dataclass
class Embedding:
    vector: np.ndarray  # float32, L2-normalised
    speech_seconds: float  # voiced audio remaining after silence trimming


class Embedder(Protocol):
    name: str
    hash: str

    def embed(self, wav: np.ndarray, sr: int) -> Embedding: ...


class ResemblyzerEmbedder:
    name = "resemblyzer-ge2e-256"

    def __init__(self) -> None:
        from resemblyzer import VoiceEncoder, preprocess_wav

        from .authn.registry import artifact

        self.artifact = artifact("resemblyzer")
        self.hash = self.artifact.verify()  # refuse to run on unexpected weights
        self._preprocess = preprocess_wav
        self._encoder = VoiceEncoder("cpu", verbose=False)
        self._lock = threading.Lock()

    def embed(self, wav: np.ndarray, sr: int) -> Embedding:
        # Resamples to 16 kHz, normalises volume and strips silence with webrtcvad.
        processed = self._preprocess(wav, source_sr=sr)
        speech_seconds = len(processed) / 16000
        if speech_seconds < 0.5:
            return Embedding(np.zeros(256, dtype=np.float32), speech_seconds)
        with self._lock:
            vec = self._encoder.embed_utterance(processed)
        return Embedding(_normalise(vec), speech_seconds)


class SherpaSpeakerEmbedder:
    """ECAPA-class x-vector models via sherpa-onnx (ONNX Runtime, CPU).

    Default: 3D-Speaker CAM++ trained on VoxCeleb2. Speech is silence-trimmed with the
    same webrtcvad preprocessing as Resemblyzer so the two verifiers see identical audio.
    """

    def __init__(self, artifact_name: str = "campplus-voxceleb", threads: int = 2) -> None:
        import sherpa_onnx
        from resemblyzer import preprocess_wav

        from .authn.registry import artifact

        self.artifact = artifact(artifact_name)
        self.hash = self.artifact.verify()
        self.name = f"{artifact_name}@{self.hash[:7]}"
        self._preprocess = preprocess_wav
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=str(self.artifact.path), num_threads=threads)
        self._ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.dim = self._ex.dim
        self._lock = threading.Lock()

    def embed(self, wav: np.ndarray, sr: int) -> Embedding:
        # These models take the raw 16 kHz waveform. Resemblyzer's VAD trimming, which the GE2E
        # model was trained with, wrecked CAM++ (impostor scores up to 0.87) and did nothing for
        # TitaNet in the Phase 4 comparison, so it is only used here to *measure* speech seconds.
        from .authn.channel import resample

        wav16 = resample(np.asarray(wav, dtype=np.float32), sr, 16000)
        speech_seconds = len(self._preprocess(wav16, source_sr=16000)) / 16000
        if speech_seconds < 0.5:
            return Embedding(np.zeros(self.dim, dtype=np.float32), speech_seconds)
        return Embedding(_normalise(self._vector(wav16)), speech_seconds)

    # sherpa-onnx's TitaNet/CAM++ graphs carry a fixed 12,288-frame mask cache (~122.9 s at the
    # 10 ms hop) and raise a broadcast error above it. Enrolments longer than that are embedded in
    # equal chunks and averaged, which is the usual way to embed long enrolment audio; anything
    # short enough for one pass takes exactly the same path it always did.
    _MAX_SAMPLES = 110 * 16000

    def _vector(self, wav16: np.ndarray) -> np.ndarray:
        if len(wav16) <= self._MAX_SAMPLES:
            return self._one(wav16)
        n = int(np.ceil(len(wav16) / self._MAX_SAMPLES))
        step = int(np.ceil(len(wav16) / n))
        vs = [_normalise(self._one(wav16[i:i + step])) for i in range(0, len(wav16), step) if len(wav16[i:i + step]) >= 8000]
        return np.mean(vs, axis=0).astype(np.float32)

    def _one(self, wav16: np.ndarray) -> np.ndarray:
        with self._lock:
            s = self._ex.create_stream()
            s.accept_waveform(16000, wav16)
            s.input_finished()
            return np.array(self._ex.compute(s), dtype=np.float32)


class FakeEmbedder:
    """Deterministic spectral fingerprint. For tests only, it is not a speaker model."""

    name = "fake-spectral-64"
    hash = "fake"

    def embed(self, wav: np.ndarray, sr: int) -> Embedding:
        frames = wav[: len(wav) // 480 * 480].reshape(-1, 480)
        voiced_frames = int(np.sum(np.sqrt(np.mean(frames**2, axis=1)) > 0.01)) if len(frames) else 0
        spectrum = np.abs(np.fft.rfft(wav, n=4096))
        freqs = np.fft.rfftfreq(4096, 1 / sr)
        bands = np.histogram(freqs, bins=64, range=(0, 4000), weights=spectrum)[0]
        return Embedding(_normalise(bands), voiced_frames * 480 / sr)


def _normalise(vec: np.ndarray) -> np.ndarray:
    vec = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(vec)
    return vec / norm if norm > 0 else vec


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(_normalise(a), _normalise(b)))


def to_bytes(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_bytes(data: bytes) -> np.ndarray:
    return np.frombuffer(data, dtype=np.float32)


def verdict_for(score: float, threshold: float) -> str:
    return "verified" if score >= threshold else "flagged"


_embedder: Embedder | None = None
_embedder_lock = threading.Lock()


def get_embedder() -> Embedder:
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                kind = get_settings().embedder
                if kind == "fake":
                    _embedder = FakeEmbedder()
                elif kind == "resemblyzer":
                    _embedder = ResemblyzerEmbedder()
                else:  # a registry name, e.g. "campplus-voxceleb"
                    _embedder = SherpaSpeakerEmbedder(kind, get_settings().torch_threads)
    return _embedder
