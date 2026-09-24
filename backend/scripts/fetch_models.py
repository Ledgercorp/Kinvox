"""Download the AASIST anti-spoofing checkpoint (1.3 MB, MIT) and verify its checksum.

    python -m scripts.fetch_models [--dest models/]
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.authn.antispoof import AASIST_SHA256  # noqa: E402

COMMIT = "a04c9863f63d44471dde8a6abcb3b082b07cd1d1"
URL = f"https://raw.githubusercontent.com/clovaai/aasist/{COMMIT}/models/weights/AASIST.pth"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dest", type=Path, default=Path(__file__).resolve().parents[1] / "models")
    args = ap.parse_args()
    args.dest.mkdir(parents=True, exist_ok=True)
    out = args.dest / "AASIST.pth"
    if out.exists() and hashlib.sha256(out.read_bytes()).hexdigest() == AASIST_SHA256:
        print(f"{out} already present and verified")
        return
    data = urllib.request.urlopen(URL, timeout=60).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != AASIST_SHA256:
        sys.exit(f"checksum mismatch: got {digest}, expected {AASIST_SHA256}")
    out.write_bytes(data)
    print(f"wrote {out} ({len(data)} bytes, sha256 verified)")


if __name__ == "__main__":
    main()
