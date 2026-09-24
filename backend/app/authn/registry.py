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
