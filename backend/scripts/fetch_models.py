"""Download and verify the ML artifacts listed in app/authn/registry.py.

    python -m scripts.fetch_models                 # fetch anything missing, verify everything
    python -m scripts.fetch_models --check-registry  # offline: registry is well-formed, present files verify

Every artifact is pinned to an exact version and SHA-256. A download that does
not match is deleted and the command fails. Nothing here resolves a "latest".
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.authn.registry import REGISTRY, ModelArtifact  # noqa: E402


def check_registry() -> int:
    bad = 0
    for a in REGISTRY.values():
        problems = []
        if len(a.sha256) != 64:
            problems.append("sha256 is not 64 hex chars")
        if not a.version or a.version.lower() in ("latest", "main", "master"):
            problems.append("version is not pinned")
        if a.url and a.version not in a.url and a.name != "resemblyzer":
            problems.append("url does not embed the pinned version")
        if not a.license:
            problems.append("licence missing")
        state = "absent"
        if a.path.exists():
            try:
                a.verify()
                state = "verified"
            except ValueError as exc:
                problems.append(str(exc))
                state = "MISMATCH"
        print(f"{a.name:12s} {a.version[:12]:12s} {state:9s} {a.license}")
        for p in problems:
            print(f"    ! {p}")
        bad += bool(problems)
    return bad


def fetch(a: ModelArtifact) -> None:
    if a.path.exists():
        try:
            a.verify()
            print(f"{a.name}: already present and verified")
            return
        except ValueError:
            print(f"{a.name}: present but checksum mismatch, re-downloading")
            a.path.unlink()
    a.path.parent.mkdir(parents=True, exist_ok=True)
    print(f"{a.name}: downloading {a.url}")
    data = urllib.request.urlopen(a.url, timeout=120).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != a.sha256 or len(data) != a.size_bytes:
        sys.exit(f"{a.name}: downloaded artifact does not match registry (sha256 {digest}, {len(data)} bytes); not saved")
    a.path.write_bytes(data)
    print(f"{a.name}: wrote {a.path} ({len(data)} bytes, sha256 verified)")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check-registry", action="store_true", help="verify without downloading")
    ap.add_argument("names", nargs="*", help="artifacts to fetch (default: all downloadable)")
    args = ap.parse_args()
    if args.check_registry:
        sys.exit(1 if check_registry() else 0)
    for name in args.names or [n for n, a in REGISTRY.items() if a.url.endswith(a.filename)]:
        fetch(REGISTRY[name])


if __name__ == "__main__":
    main()
