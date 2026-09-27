"""Registry of every ML artifact Kinvox may load.

Every entry pins an exact version (a commit or release), the expected SHA-256,
the licence and the source. Loaders refuse artifacts whose hash does not match,
and the fetcher never resolves a "latest" URL. Evidence records carry the hash
so a stored decision can be tied to the exact weights that produced it.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

from ..config import BACKEND_DIR

MODELS_DIR = BACKEND_DIR / "models"


@dataclass(frozen=True)
class ModelArtifact:
    name: str  # registry key
    version: str  # commit / release tag the artifact is pinned to
    filename: str
    sha256: str
    size_bytes: int
    url: str  # must embed the pinned version; never a branch name
    license: str
    source: str
    notes: str = ""

    @property
    def path(self) -> Path:
        if self.name == "resemblyzer":
            import resemblyzer

            return Path(resemblyzer.__file__).with_name(self.filename)
        return MODELS_DIR / self.filename

    def verify(self, path: Path | None = None) -> str:
        """Return the sha256 of the file on disk, raising if missing or mismatched."""
        p = path or self.path
        if not p.exists():
            raise FileNotFoundError(f"{self.name}: {p} is missing (run: python -m scripts.fetch_models)")
        digest = hashlib.sha256(p.read_bytes()).hexdigest()
        if digest != self.sha256:
            raise ValueError(f"{self.name}: checksum mismatch, got {digest}, expected {self.sha256}; refusing to load")
        return digest


REGISTRY: dict[str, ModelArtifact] = {
    "aasist": ModelArtifact(
        name="aasist",
        version="a04c9863f63d44471dde8a6abcb3b082b07cd1d1",
        filename="AASIST.pth",
        sha256="51d2d9cf0738172f61e2a384ec50a54a55363240f67c971ed55a92435bc1a1c0",
        size_bytes=1281532,
        url="https://raw.githubusercontent.com/clovaai/aasist/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/models/weights/AASIST.pth",
        license="MIT (NAVER Corp.)",
        source="https://github.com/clovaai/aasist, trained on ASVspoof 2019 LA",
        notes="Anti-spoofing baseline. See docs/ANTISPOOF.md.",
    ),
    "aasist-l": ModelArtifact(
        name="aasist-l",
        version="a04c9863f63d44471dde8a6abcb3b082b07cd1d1",
        filename="AASIST-L.pth",
        sha256="814331d088032bb4c3fa61cc014789eadeed464209dd094ab3a2dd6ffbdce27a",
        size_bytes=426428,
        url="https://raw.githubusercontent.com/clovaai/aasist/a04c9863f63d44471dde8a6abcb3b082b07cd1d1/models/weights/AASIST-L.pth",
        license="MIT (NAVER Corp.)",
        source="https://github.com/clovaai/aasist, trained on ASVspoof 2019 LA",
        notes="Lightweight AASIST variant (85K params). Same training data as aasist: NOT an independent detector.",
    ),
    "whisper-tiny.en": ModelArtifact(
        name="whisper-tiny.en",
        version="asr-models",  # release tag; it is mutable upstream, so the sha256 below is the real pin
        filename="asr/sherpa-onnx-whisper-tiny.en.tar.bz2",
        sha256="2bd6cf965c8bb3e068ef9fa2191387ee63a9dfa2a4e37582a8109641c20005dd",
        size_bytes=0,  # filled in by scripts/fetch_models.py --check-registry output; verified by hash only
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.en.tar.bz2",
        license="MIT (OpenAI Whisper weights, converted to ONNX by k2-fsa; sherpa-onnx is Apache-2.0)",
        source="https://github.com/k2-fsa/sherpa-onnx",
        notes="Offline English ASR for challenge-response. Extracted next to the tarball.",
    ),
    "whisper-base.en": ModelArtifact(
        name="whisper-base.en",
        version="asr-models",  # release tag; it is mutable upstream, so the sha256 below is the real pin
        filename="asr/sherpa-onnx-whisper-base.en.tar.bz2",
        sha256="475bc7052ce299c007f6d5d5407ba8601f819a2867f6eecee510ed17df581542",
        size_bytes=0,
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-base.en.tar.bz2",
        license="MIT (OpenAI Whisper weights, converted to ONNX by k2-fsa; sherpa-onnx is Apache-2.0)",
        source="https://github.com/k2-fsa/sherpa-onnx",
        notes="Larger ASR option; ~2x slower than tiny.en on CPU.",
    ),
    "campplus-voxceleb": ModelArtifact(
        name="campplus-voxceleb",
        version="speaker-recongition-models",  # sherpa-onnx release tag (mutable upstream); the sha256 is the pin
        filename="speaker/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        sha256="357a834f702b80161e5b981182c038e18553c1f2ca752ed6cec2052365d4129b",
        size_bytes=29596978,
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/3dspeaker_speech_campplus_sv_en_voxceleb_16k.onnx",
        license="Apache-2.0 (3D-Speaker, Alibaba; ONNX export by k2-fsa)",
        source="https://github.com/modelscope/3D-Speaker (CAM++ trained on VoxCeleb2), exported at https://github.com/k2-fsa/sherpa-onnx",
        notes="ECAPA-class speaker verifier (CAM++: D-TDNN with context-aware masking). Challenger to Resemblyzer.",
    ),
    "titanet-large": ModelArtifact(
        name="titanet-large",
        version="speaker-recongition-models",
        filename="speaker/nemo_en_titanet_large.onnx",
        sha256="d51abcf31717ef28162f26acb9d44dd4127c3d44c9b8624f699f3425daca8e77",
        size_bytes=101405493,
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_large.onnx",
        license="CC-BY-4.0 (NVIDIA NeMo model card); ONNX export by k2-fsa",
        source="NVIDIA NeMo titanet_large (VoxCeleb1/2, Fisher, Switchboard, LibriSpeech...), exported at https://github.com/k2-fsa/sherpa-onnx",
        notes="Second ECAPA-class verifier, evaluated for comparison only.",
    ),
    "silero-vad": ModelArtifact(
        name="silero-vad",
        version="asr-models",
        filename="speaker/silero_vad.onnx",
        sha256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
        size_bytes=643854,
        url="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx",
        license="MIT (Silero VAD v4/v5)",
        source="https://github.com/snakers4/silero-vad via k2-fsa/sherpa-onnx",
        notes="Evaluated as a replacement for webrtcvad in quality analysis; not yet wired in.",
    ),
    # Resemblyzer's GE2E encoder ships inside the pip package (resemblyzer==0.1.4); it is
    # hashed at load time by app/voice.py rather than downloaded here.
    "resemblyzer": ModelArtifact(
        name="resemblyzer",
        version="0.1.4",
        filename="pretrained.pt",  # inside site-packages/resemblyzer/
        sha256="39373b86598fa3da9fcddee6142382efe09777e8d37dc9c0561f41f0070f134e",
        size_bytes=17090379,
        url="https://pypi.org/project/Resemblyzer/0.1.4/",
        license="Apache-2.0",
        source="https://github.com/resemble-ai/Resemblyzer",
        notes="Speaker encoder (GE2E, 256-d). Bundled with the pip package.",
    ),
}


def artifact(name: str) -> ModelArtifact:
    return REGISTRY[name]
