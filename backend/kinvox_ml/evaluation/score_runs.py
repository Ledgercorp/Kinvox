"""Score every window of a bank with trained Kinvox-CM runs, loading each checkpoint through the
hash-checked runtime loader (a checkpoint whose SHA-256 differs from its experiment record is
refused, never silently used):

    python -m kinvox_ml.evaluation.score_runs <bank_name> <run_dir> [<run_dir> ...]

-> bank_<name>/cm_<experiment_id>.npy  (per-window spoof logits, aligned with the bank index)
The SSL head needs bank_<name>/ssl.npy (kinvox_ml.features.extract_ssl) first.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

from ..data import Bank
from ..runtime import load_run
from ..training.run import FeatData, WaveData, score


def score_bank(bank: Bank, run_dir: Path) -> np.ndarray:
    model, exp = load_run(run_dir)
    ids = np.arange(len(bank))
    Data = FeatData if exp["architecture"] == "sslhead" else WaveData
    return score(model, Data(bank, ids, 0), ids)


def main(name: str, run_dirs: list[str]) -> None:
    torch.set_num_threads(4)
    b = Bank(name)
    for d in run_dirs:
        exp = json.loads((Path(d) / "experiment.json").read_text())
        out = b.dir / f"cm_{exp['experiment_id']}.npy"
        s = score_bank(b, Path(d))
        np.save(out, s)
        print(out, s.shape, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
