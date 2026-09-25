"""Load promoted Kinvox-CM models safely.

A model is loaded only from a run directory whose experiment.json names the checkpoint's
SHA-256; a missing file, a hash mismatch or an unreadable checkpoint raises, and the caller
(the app's detector adapter) must treat that as "detector unavailable", never as "clear".
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from .models.cm import ARCHS


class CheckpointError(RuntimeError):
    pass


def load_run(run_dir: Path) -> tuple[torch.nn.Module, dict]:
    run_dir = Path(run_dir)
    exp_path = run_dir / "experiment.json"
    if not exp_path.exists():
        raise CheckpointError(f"{run_dir}: no experiment.json")
    exp = json.loads(exp_path.read_text())
    ck = run_dir / "checkpoint.pt"
    if not ck.exists():
        raise CheckpointError(f"{run_dir}: checkpoint missing")
    got = hashlib.sha256(ck.read_bytes()).hexdigest()
    if got != exp["checkpoint_hash"]:
        raise CheckpointError(f"{run_dir}: checkpoint hash mismatch ({got[:12]} != {exp['checkpoint_hash'][:12]})")
    model = ARCHS[exp["architecture"]](**exp.get("config", {}).get("model_kwargs", {}))
    try:
        model.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    except Exception as exc:  # truncated / wrong architecture
        raise CheckpointError(f"{run_dir}: checkpoint unreadable: {exc}") from exc
    model.eval()
    return model, exp
