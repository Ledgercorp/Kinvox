"""Score every window of a bank with the Phase 2-4 baseline detectors (AASIST, AASIST-L), stored
as spoof logits so they fuse and compare on the same scale as Kinvox-CM:

    python -m kinvox_ml.evaluation.score_baselines <bank_name>

-> bank_<name>/{aasist,aasist-l}.npy  (logit of the mean window P(spoof), clipped to [1e-6, 1-1e-6])
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

from ..data import Bank


def main(name: str) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.authn.antispoof import AasistDetector

    b = Bank(name)
    for variant in ("aasist", "aasist-l"):
        out = b.dir / f"{variant}.npy"
        if out.exists():
            continue
        d = AasistDetector(variant, threads=int(os.environ.get("KINVOX_AASIST_THREADS", "2")))
        s = np.zeros(len(b), np.float32)
        for i in range(len(b)):
            p = d.score(b.wav(i)).probability
            p = min(max(float(p), 1e-6), 1 - 1e-6)
            s[i] = np.log(p / (1 - p))
            if i % 500 == 0:
                print(f"  {variant} {name}: {i}/{len(b)}", flush=True)
        np.save(out, s)


if __name__ == "__main__":
    main(sys.argv[1])
