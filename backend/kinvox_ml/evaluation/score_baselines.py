"""Score every window of a bank with the Phase 2-4 baseline detector (AASIST), stored as spoof
logits so it fuses and compares on the same scale as Kinvox-CM:

    python -m kinvox_ml.evaluation.score_baselines <bank> [--variant aasist] [--shard i/n]
    python -m kinvox_ml.evaluation.score_baselines <bank> --merge [--variant aasist] --shards n

-> bank_<name>/<variant>.npy  (logit of P(spoof), clipped to [1e-6, 1-1e-6])

Shards are resumable: each keeps <variant>.shard<i>of<n>.npy plus a done-count and checkpoints
every 100 windows. AASIST-L is not scored by default: it shares AASIST's lineage (architecture
and training data), so it adds no independent evidence (docs/ANTISPOOF.md, Phase 4).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

from ..data import Bank


def shard_range(n: int, i: int, k: int) -> tuple[int, int]:
    return n * i // k, n * (i + 1) // k


def score_shard(name: str, variant: str, i: int, k: int) -> Path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.authn.antispoof import AasistDetector

    b = Bank(name)
    lo, hi = shard_range(len(b), i, k)
    part = b.dir / f"{variant}.shard{i}of{k}.npy"
    done_p = b.dir / f"{variant}.shard{i}of{k}.done"
    s = np.load(part) if part.exists() else np.full(hi - lo, np.nan, np.float32)
    start = int(done_p.read_text()) if done_p.exists() else 0
    d = AasistDetector(variant, threads=int(os.environ.get("KINVOX_AASIST_THREADS", "2")))
    for j in range(start, hi - lo):
        p = min(max(float(d.score(b.wav(lo + j)).probability), 1e-6), 1 - 1e-6)
        s[j] = np.log(p / (1 - p))
        if (j + 1) % 100 == 0 or j + 1 == hi - lo:
            np.save(part, s)
            done_p.write_text(str(j + 1))
            print(f"  {variant} {name} shard {i}/{k}: {j + 1}/{hi - lo}", flush=True)
    return part


def merge(name: str, variant: str, k: int) -> Path:
    b = Bank(name)
    parts = []
    for i in range(k):
        lo, hi = shard_range(len(b), i, k)
        s = np.load(b.dir / f"{variant}.shard{i}of{k}.npy")
        if len(s) != hi - lo or not np.isfinite(s).all():
            raise ValueError(f"shard {i} incomplete")
        parts.append(s)
    out = b.dir / f"{variant}.npy"
    np.save(out, np.concatenate(parts))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("bank")
    ap.add_argument("--variant", default="aasist")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--shards", type=int, default=1)
    a = ap.parse_args()
    if a.merge:
        print(merge(a.bank, a.variant, a.shards))
        return
    i, k = map(int, a.shard.split("/"))
    score_shard(a.bank, a.variant, i, k)
    if k == 1:
        print(merge(a.bank, a.variant, 1))


if __name__ == "__main__":
    main()
