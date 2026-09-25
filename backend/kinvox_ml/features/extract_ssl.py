"""Compute pooled WavLM-Large features for every window of a bank, aligned with its index:

    python -m kinvox_ml.features.extract_ssl <bank_name> [--workers 1]

Writes p5_cache/bank_<name>/ssl.npy (N, 13, 2048) float16 and ssl.json (encoder hash, layers,
runtime). Resumable: partial results are kept in ssl.partial.npy with a done-count.
"""

from __future__ import annotations

import json
import sys
import time

import os

import numpy as np
import torch

from ..data import Bank
from ..registry import ARTIFACTS
from .ssl import DIM, N_LAYERS, load_wavlm, pooled_layers


def main(name: str) -> None:
    torch.set_num_threads(int(os.environ.get("KINVOX_SSL_THREADS", "2")))
    b = Bank(name)
    part = b.dir / "ssl.partial.npy"
    done_path = b.dir / "ssl.done"
    n = len(b)
    arr = np.lib.format.open_memmap(part, mode="r+" if part.exists() else "w+", dtype=np.float16, shape=(n, N_LAYERS + 1, 2 * DIM))
    start = int(done_path.read_text()) if done_path.exists() else 0
    m = load_wavlm()
    t0 = time.time()
    for i in range(start, n):
        arr[i] = pooled_layers(b.wav(i), m)
        if i % 100 == 0:
            arr.flush()
            done_path.write_text(str(i))  # windows < i are complete
            el = time.time() - t0
            print(f"  ssl {name}: {i}/{n} ({el / max(1, i - start + 1):.2f}s/window)", flush=True)
    arr.flush()
    del arr
    part.rename(b.dir / "ssl.npy")
    done_path.unlink(missing_ok=True)
    (b.dir / "ssl.json").write_text(json.dumps({"encoder": "WavLM-Large", "encoder_sha256": ARTIFACTS["WavLM-Large.pt"]["sha256"],
                                                "layers": list(range(N_LAYERS + 1)), "pooling": "mean,std", "windows": n,
                                                "seconds": round(time.time() - t0, 1)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
