"""Pre-compute harness features in parallel worker processes (same cache keys as eval_matching).

    for i in 0 1 2 3; do OMP_NUM_THREADS=1 python -m scripts.warm_cache eval_data --shard $i/4 & done; wait

Single-threaded workers were measured ~2.5x faster in aggregate than one 4-thread
process for these small models.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.authn.antispoof import AasistDetector  # noqa: E402
from app.authn.challenge import WhisperRecognizer  # noqa: E402
from app.voice import ResemblyzerEmbedder  # noqa: E402
from scripts.eval_matching import CONDITIONS, DETECTORS, FeatureCache, discover  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--cache", type=Path, default=Path("eval_cache"))
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--partitions", default="calib,final")
    ap.add_argument("--max-trial-s", type=float, default=8.0)
    args = ap.parse_args()
    i, n = (int(x) for x in args.shard.split("/"))
    import torch

    torch.set_num_threads(1)
    embedder = ResemblyzerEmbedder()
    detectors = [AasistDetector(d, threads=1) for d in DETECTORS]
    recognizer = WhisperRecognizer("whisper-tiny.en", threads=1)
    cache = FeatureCache(args.cache, embedder, detectors, recognizer, args.max_trial_s)
    _, clips = discover(args.data)
    parts = set(args.partitions.split(","))
    work = [(c, cond) for cond in args.conditions.split(",") for c in clips if c.partition in parts]
    mine = work[i::n]
    t0 = time.time()
    for k, (c, cond) in enumerate(mine):
        cache.get(c, cond)
        if (k + 1) % 50 == 0:
            print(f"shard {i}: {k + 1}/{len(mine)} ({time.time() - t0:.0f}s)", flush=True)
    print(f"shard {i}: done {len(mine)} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
