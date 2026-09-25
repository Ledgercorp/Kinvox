"""Reproducible Kinvox-CM training.

    python -m kinvox_ml.training.run configs/<name>.json

Each run writes kinvox_ml/runs/<experiment_id>/:
    experiment.json   everything needed to reproduce and audit the run (see EXPERIMENT_FIELDS)
    checkpoint.pt     model state (gitignored; its SHA-256 is in experiment.json)
    scores_*.npy      per-window logits on the evaluation sub-splits

Training data is always sub_split == "train-fit" of the TRAIN bank; early stopping uses
"train-val" (speaker-disjoint, same generator families). The CALIB bank is scored after
training for model selection; it is never used to update weights.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..data import Bank
from ..manifest import MANIFEST, manifest_hash
from ..models.cm import ARCHS, n_params
from ..registry import BACKEND

RUNS = Path(__file__).resolve().parents[1] / "runs"
EXPERIMENT_FIELDS = (
    "experiment_id", "git_commit", "git_dirty", "architecture", "model_family", "parameters", "initialization", "seed",
    "train_manifest", "validation_manifest", "augmentation", "optimizer", "learning_rate", "weight_decay", "scheduler",
    "max_epochs", "epochs_run", "samples_per_epoch", "early_stopping", "batch_size", "crop_seconds", "class_balance",
    "model_hash", "checkpoint_hash", "metrics", "hardware", "runtime_seconds",
)


def git(*args) -> str:
    return subprocess.run(["git", *args], cwd=BACKEND, capture_output=True, text=True).stdout.strip()


def eer(bona: np.ndarray, spoof: np.ndarray) -> tuple[float, float]:
    """EER with spoof scores high. Own implementation (the ASVspoof reference code is CC BY-NC-SA
    or unlicensed wherever it appears; see docs/OPEN_SOURCE_INTEGRATIONS.md)."""
    bona, spoof = np.asarray(bona, float), np.asarray(spoof, float)
    if len(bona) == 0 or len(spoof) == 0:
        return float("nan"), float("nan")
    thr = np.unique(np.concatenate([bona, spoof]))
    frr = np.array([(spoof < t).mean() for t in thr])  # spoof missed
    far = np.array([(bona >= t).mean() for t in thr])  # bona fide flagged
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2), float(thr[i])


def _state_hash(model: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


class WaveData:
    """Batches of random crops from a Bank (raw audio models)."""

    def __init__(self, bank: Bank, idx: np.ndarray, crop: int):
        self.bank, self.idx, self.crop = bank, idx, crop
        self.y = bank.labels()

    def batch(self, ids: np.ndarray, rng: np.random.Generator | None):
        xs, ls = [], []
        for i in ids:
            w = self.bank.wav(int(i))
            if rng is not None and len(w) > self.crop:
                s = int(rng.integers(0, len(w) - self.crop + 1))
                w = w[s:s + self.crop]
            xs.append(w)
            ls.append(len(w))
        n = max(ls)
        x = np.zeros((len(xs), n), np.float32)
        for j, w in enumerate(xs):
            x[j, : len(w)] = w
        return (torch.from_numpy(x), torch.tensor(ls)), torch.from_numpy(self.y[ids].astype(np.float32))


class FeatData:
    """Batches of cached pooled SSL features (bank_<name>/ssl.npy aligned with the bank index)."""

    def __init__(self, bank: Bank, idx: np.ndarray, crop: int = 0):
        self.bank, self.idx = bank, idx
        self.f = np.load(bank.dir / "ssl.npy", mmap_mode="r")
        self.y = bank.labels()

    def batch(self, ids: np.ndarray, rng=None):
        return (torch.from_numpy(np.asarray(self.f[ids], dtype=np.float32)),), torch.from_numpy(self.y[ids].astype(np.float32))


def score(model: nn.Module, data, ids: np.ndarray, batch: int = 64) -> np.ndarray:
    model.eval()
    out = []
    with torch.inference_mode():
        for s in range(0, len(ids), batch):
            xb, _ = data.batch(ids[s:s + batch], None)
            out.append(model(*xb).cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def run(cfg: dict) -> Path:
    t_start = time.time()
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(int(cfg.get("threads", 4)))
    arch = cfg["architecture"]
    model = ARCHS[arch](**cfg.get("model_kwargs", {}))
    init_hash = _state_hash(model)

    train_bank = Bank(cfg["train_bank"])
    fit = train_bank.select(sub_split="train-fit", **cfg.get("train_filter", {}))
    val = train_bank.select(sub_split="train-val")
    Data = FeatData if arch == "sslhead" else WaveData
    crop = int(float(cfg.get("crop_seconds", 2.5)) * 16000)
    dfit, dval = Data(train_bank, fit, crop), Data(train_bank, val, crop)

    y = train_bank.labels()
    pos = max(1, int(y[fit].sum()))
    neg = max(1, len(fit) - pos)
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos))
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=float(cfg.get("weight_decay", 1e-4)))
    epochs = int(cfg.get("max_epochs", 20))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bs = int(cfg.get("batch_size", 32))
    spe = int(cfg.get("samples_per_epoch", len(fit)))
    patience = int(cfg.get("patience", 4))

    # ---- hard-negative mining (optional): the previous run scores train-fit; the windows it got
    # most wrong (spoofs scored lowest, bona fide scored highest) are oversampled. Mining reads
    # train-fit only, never calib or final data.
    hard = None
    hn = cfg.get("hard_negative")
    if hn:
        from ..runtime import load_run

        prev, prev_exp = load_run(Path(hn["from_run"]))
        ps = score(prev, Data(train_bank, fit, crop), fit)
        err = np.where(y[fit] == 1, -ps, ps)  # higher = more wrong
        k = max(1, int(len(fit) * float(hn.get("top_fraction", 0.2))))
        hard = fit[np.argsort(-err)[:k]]
        hn = {**hn, "from_checkpoint_hash": prev_exp["checkpoint_hash"], "pool": int(k),
              "pool_spoof_fraction": float(y[hard].mean())}

    exp_id = cfg.get("experiment_id") or f"{arch}-{time.strftime('%Y%m%dT%H%M%S')}-s{seed}"
    out = RUNS / exp_id
    out.mkdir(parents=True, exist_ok=True)
    best, best_ep, history, bad = float("inf"), -1, [], 0
    for ep in range(epochs):
        model.train()
        order = rng.choice(fit, size=min(spe, len(fit)), replace=False)
        if hard is not None:  # replace a share of the epoch with hard windows
            nh = int(len(order) * float(hn.get("mix", 0.3)))
            order = np.concatenate([order[: len(order) - nh], rng.choice(hard, size=nh, replace=len(hard) < nh)])
            rng.shuffle(order)
        tot, n = 0.0, 0
        t0 = time.time()
        for s in range(0, len(order), bs):
            ids = order[s:s + bs]
            xb, yb = dfit.batch(ids, rng)
            opt.zero_grad()
            loss = lossf(model(*xb), yb)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * len(ids)
            n += len(ids)
        sched.step()
        sv = score(model, dval, val)
        e, _ = eer(sv[y[val] == 0], sv[y[val] == 1])
        vloss = float(lossf(torch.from_numpy(sv), torch.from_numpy(y[val].astype(np.float32))))
        history.append({"epoch": ep, "train_loss": round(tot / max(n, 1), 4), "val_loss": round(vloss, 4), "val_eer": round(e, 4),
                        "seconds": round(time.time() - t0, 1)})
        print(json.dumps(history[-1]), flush=True)
        if vloss < best - 1e-4:
            best, best_ep, bad = vloss, ep, 0
            torch.save(model.state_dict(), out / "checkpoint.pt")
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(torch.load(out / "checkpoint.pt", map_location="cpu"))

    metrics = {"history": history, "best_epoch": best_ep}
    sv = score(model, dval, val)
    np.save(out / "scores_train-val.npy", sv)
    np.save(out / "idx_train-val.npy", val)
    metrics["train_val_eer"] = eer(sv[y[val] == 0], sv[y[val] == 1])[0]
    for bank_name in cfg.get("score_banks", []):
        b = Bank(bank_name)
        ids = np.arange(len(b))
        s = score(model, Data(b, ids, crop), ids)
        np.save(out / f"scores_{bank_name}.npy", s)
        yb = b.labels()
        metrics[f"{bank_name}_eer_all"] = eer(s[yb == 0], s[yb == 1])[0]

    cpu = ""
    try:
        cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    rec = {
        "experiment_id": exp_id, "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain", "--", "kinvox_ml", ":!kinvox_ml/runs")),
        "architecture": arch, "model_family": ARCHS[arch].family, "parameters": n_params(model),
        "initialization": {"type": "torch default (random)", "seed": seed, "state_sha256": init_hash}, "seed": seed,
        "train_manifest": {"manifest": str(MANIFEST.relative_to(BACKEND)), "manifest_sha256": manifest_hash(),
                           "bank": cfg["train_bank"], "bank_index_sha256": train_bank.meta["index_sha256"], "sub_split": "train-fit",
                           "filter": cfg.get("train_filter", {}), "windows": int(len(fit)), "spoof_windows": pos},
        "validation_manifest": {"bank": cfg["train_bank"], "sub_split": "train-val", "windows": int(len(val))},
        "augmentation": {"bank_variants": train_bank.meta["variants"], "max_ops": train_bank.meta["max_ops"], "module": "kinvox_ml/augment.py",
                         "random_crop_seconds": cfg.get("crop_seconds", 2.5) if arch != "sslhead" else None},
        "optimizer": "AdamW", "learning_rate": cfg.get("lr", 1e-3), "weight_decay": cfg.get("weight_decay", 1e-4),
        "scheduler": f"CosineAnnealingLR(T_max={epochs})", "max_epochs": epochs, "epochs_run": len(history),
        "samples_per_epoch": spe, "early_stopping": {"monitor": "train-val BCE", "patience": patience, "best_epoch": best_ep},
        "batch_size": bs, "crop_seconds": cfg.get("crop_seconds", 2.5), "class_balance": {"pos_weight": round(neg / pos, 4)},
        "model_hash": _state_hash(model), "checkpoint_hash": _file_hash(out / "checkpoint.pt"),
        "metrics": metrics, "hardware": {"cpu": cpu, "threads": torch.get_num_threads(), "gpu": torch.cuda.is_available(),
                                         "torch": torch.__version__, "python": platform.python_version()},
        "runtime_seconds": round(time.time() - t_start, 1), "config": cfg, "hard_negative": hn,
    }
    assert all(k in rec for k in EXPERIMENT_FIELDS)
    (out / "experiment.json").write_text(json.dumps(rec, indent=1, default=float))
    return out


if __name__ == "__main__":
    print(run(json.loads(Path(sys.argv[1]).read_text())))
