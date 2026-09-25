"""Countermeasure heads on frozen backbone features, with anti-shortcut training options.

Input: pooled per-layer statistics (L, 2D) from p6.backbones. Model: learned softmax weights over
layers -> 2-layer MLP embedding (128) -> spoof logit. Optional corpus branch for
domain-adversarial training (gradient reversal) and corpus probing.

Training modes (all fitted on TRAIN train-fit, early-stopped on TRAIN train-val):
    plain       class-balanced BCE
    balanced    sampler weights equalise (corpus, label) cells: no corpus dominates either class
    dann        balanced + gradient-reversal corpus classifier on the embedding (lambda ramps 0 -> lam)
    groupdro    balanced + worst-corpus reweighting (exponentiated-gradient group DRO)
"""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..registry import BACKEND
from .registry6 import MAX_CONSTRUCTED_SHARE, construction

RUNS6 = BACKEND / "kinvox_ml" / "runs_p6"


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Head(nn.Module):
    def __init__(self, n_layers: int, dim2: int, n_corpora: int = 0, hidden: int = 256, emb: int = 128, dropout: float = 0.3):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim2)
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, emb), nn.GELU())
        self.out = nn.Linear(emb, 1)
        self.corpus = nn.Linear(emb, n_corpora) if n_corpora else None
        self.family = {"model_family": "frozen-backbone+mlp-head", "representation_family": "ssl-or-asr-encoder", "training_dataset_family": "kinvox-p6"}

    def embed(self, x):
        w = torch.softmax(self.layer_w, 0)
        return self.mlp(self.norm((x * w[None, :, None]).sum(1)))

    def forward(self, x, lam: float = 0.0):
        e = self.embed(x)
        z = self.out(e).squeeze(-1)
        if self.corpus is None:
            return z, None
        return z, self.corpus(GradReverse.apply(e, lam))


def _state_hash(m: nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(m.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def eer(bona, spoof) -> float:
    bona, spoof = np.asarray(bona, float), np.asarray(spoof, float)
    if not len(bona) or not len(spoof):
        return float("nan")
    thr = np.unique(np.concatenate([bona, spoof]))
    frr = np.array([(spoof < t).mean() for t in thr])
    far = np.array([(bona >= t).mean() for t in thr])
    i = int(np.argmin(np.abs(frr - far)))
    return float((frr[i] + far[i]) / 2)


def cap_constructed(rows: list[int], idx: list[dict], share: float) -> np.ndarray:
    """Drop constructed-utterance bona fide rows (deterministically, by clip hash) until they are at
    most `share` of the bona fide rows. Spoof rows are untouched."""
    bona = [i for i in rows if idx[i]["label"] == "bonafide"]
    con = [i for i in bona if construction(idx[i].get("corpus")) == "constructed-isolated-clips"]
    nat = len(bona) - len(con)
    keep_con = int(np.floor(share / (1 - share) * nat)) if share < 1 else len(con)
    if len(con) <= keep_con:
        return np.array(rows, dtype=np.int64)
    rank = sorted(con, key=lambda i: hashlib.sha256(f"kinvox-p6-capcon:{idx[i]['clip_id']}:{idx[i].get('condition')}".encode()).hexdigest())
    drop = set(rank[keep_con:])
    return np.array([i for i in rows if i not in drop], dtype=np.int64)


def balanced_weights(fit: np.ndarray, grp: np.ndarray, idx: list[dict], share: float) -> np.ndarray:
    """Sampling weights: half the mass on bona fide, half on spoofs. Bona fide mass is split
    natural (1 - share) / constructed (share), equally across corpora inside each domain; spoof
    mass equally across spoof groups. No corpus (and no construction domain) dominates."""
    bona = {g for g in set(grp[fit]) if g.endswith("|bonafide")}
    nat = sorted(g for g in bona if construction(g.split("|")[0]) != "constructed-isolated-clips")
    con = sorted(bona - set(nat))
    spf = sorted(set(grp[fit]) - bona)
    counts = {g: int((grp[fit] == g).sum()) for g in set(grp[fit])}
    s = share if (nat and con) else (1.0 if con else 0.0)
    mass = {**{g: 0.5 * (1 - s) / len(nat) for g in nat}, **{g: 0.5 * s / len(con) for g in con}, **{g: 0.5 / len(spf) for g in spf}}
    p = np.array([mass[grp[i]] / counts[grp[i]] for i in fit])
    return p / p.sum()


def train_head(bank, feats: np.ndarray, cfg: dict) -> tuple[Path, Head]:
    """bank: Bank6 (index rows), feats: (N, L, 2D) memmap. Returns run dir and trained model."""
    t0 = time.time()
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(int(cfg.get("threads", 4)))
    idx = bank.index
    y = bank.labels().astype(np.float32)
    allowed = set(cfg.get("commercial_states", ["true"]))
    exclude_corpora = set(cfg.get("exclude_corpora", []))

    def ok(r):
        if r.get("commercial_safe", "unknown") not in allowed:
            return False
        if r["label"] == "bonafide" and r.get("corpus") in exclude_corpora:
            return False
        if r["label"] != "bonafide" and cfg.get("exclude_generators") and r.get("generator") in cfg["exclude_generators"]:
            return False
        return True

    fit = cap_constructed([i for i, r in enumerate(idx) if r["sub_split"] == "train-fit" and ok(r)], idx, cfg.get("max_constructed_share", MAX_CONSTRUCTED_SHARE))
    val = cap_constructed([i for i, r in enumerate(idx) if r["sub_split"] == "train-val" and ok(r)], idx, cfg.get("max_constructed_share", MAX_CONSTRUCTED_SHARE))
    corpora = sorted({(r.get("corpus") if r["label"] == "bonafide" else "synthetic") for r in idx})
    cid = np.array([corpora.index(r.get("corpus") if r["label"] == "bonafide" else "synthetic") for r in idx])
    # genuine corpus groups for balancing / DRO; spoofs grouped by the corpus they imitate when known
    grp = np.array([(r.get("corpus") if r["label"] == "bonafide" else (r.get("target_corpus") or "synthetic")) + "|" + r["label"] for r in idx])
    mode = cfg.get("mode", "plain")
    L, D = feats.shape[1], feats.shape[2]
    model = Head(L, D, n_corpora=len(corpora) if mode == "dann" else 0)
    init_hash = _state_hash(model)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=float(cfg.get("weight_decay", 0.01)))
    pos = max(1.0, y[fit].sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(fit) - pos) / pos), reduction="none")
    bs, epochs, patience = int(cfg.get("batch_size", 64)), int(cfg.get("max_epochs", 40)), int(cfg.get("patience", 6))
    groups = sorted(set(grp[fit]))
    if mode in ("balanced", "dann", "groupdro"):
        p = balanced_weights(fit, grp, idx, cfg.get("max_constructed_share", MAX_CONSTRUCTED_SHARE))
    else:
        p = None
    q = np.ones(len(groups)) / len(groups)  # group DRO weights
    X = lambda ids: torch.from_numpy(np.asarray(feats[ids], np.float32))
    out = RUNS6 / cfg["experiment_id"]
    out.mkdir(parents=True, exist_ok=True)
    best, best_ep, bad, hist = float("inf"), -1, 0, []
    for ep in range(epochs):
        model.train()
        order = rng.choice(fit, size=len(fit), replace=p is not None, p=p)
        lam = float(cfg.get("dann_lambda", 0.3)) * min(1.0, ep / 5.0)
        tot = 0.0
        for s in range(0, len(order), bs):
            ids = np.sort(order[s:s + bs])
            z, c = model(X(ids), lam)
            l = lossf(z, torch.from_numpy(y[ids]))
            if mode == "groupdro":
                gi = np.array([groups.index(grp[i]) for i in ids])
                gl = torch.stack([l[torch.from_numpy(gi == g)].mean() if (gi == g).any() else torch.zeros(()) for g in range(len(groups))])
                q = q * np.exp(float(cfg.get("dro_eta", 0.05)) * gl.detach().numpy())
                q /= q.sum()
                loss = (torch.from_numpy(q).float() * gl).sum()
            else:
                loss = l.mean()
            if c is not None:
                loss = loss + nn.functional.cross_entropy(c, torch.from_numpy(cid[ids]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss) * len(ids)
        model.eval()
        with torch.inference_mode():
            zv = torch.cat([model(X(val[s:s + 512]))[0] for s in range(0, len(val), 512)])
        vl = float(lossf(zv, torch.from_numpy(y[val])).mean())
        ve = eer(zv.numpy()[y[val] == 0], zv.numpy()[y[val] == 1])
        hist.append({"epoch": ep, "train_loss": round(tot / len(order), 4), "val_loss": round(vl, 4), "val_eer": round(ve, 4)})
        if vl < best - 1e-4:
            best, best_ep, bad = vl, ep, 0
            torch.save(model.state_dict(), out / "checkpoint.pt")
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(torch.load(out / "checkpoint.pt", map_location="cpu"))
    model.eval()
    ck = out / "checkpoint.pt"
    fit_states = [idx[i].get("commercial_safe", "unknown") for i in fit]
    rec = {"experiment_id": cfg["experiment_id"], "backbone": cfg["backbone"], "mode": mode, "config": cfg, "seed": seed,
           "initialization": {"type": "torch default", "state_sha256": init_hash}, "train_windows": int(len(fit)), "val_windows": int(len(val)),
           "train_spoof_windows": int(y[fit].sum()), "corpora": corpora, "groups": groups,
           "bonafide_windows_by_construction": {k: int(sum(1 for i in fit if idx[i]["label"] == "bonafide" and construction(idx[i].get("corpus")) == k))
                                                for k in ("natural-utterance", "constructed-isolated-clips")},
           "trained_generators": sorted({idx[i].get("generator") for i in fit if idx[i]["label"] != "bonafide" and idx[i].get("generator")}),
           "trained_bonafide_corpora": sorted({idx[i].get("corpus") for i in fit if idx[i]["label"] == "bonafide"}),
           "training_commercial_safe": "true" if set(fit_states) == {"true"} else ("false" if "false" in fit_states else "unknown"),
           "bank_index_sha256": bank.meta["index_sha256"], "history": hist, "best_epoch": best_ep,
           "model_hash": _state_hash(model), "checkpoint_hash": hashlib.sha256(ck.read_bytes()).hexdigest(),
           "parameters": int(sum(p.numel() for p in model.parameters())), "runtime_seconds": round(time.time() - t0, 1),
           "hardware": {"threads": torch.get_num_threads(), "torch": torch.__version__}}
    (out / "experiment.json").write_text(json.dumps(rec, indent=1, default=float))
    return out, model


def load_head(run_dir: Path, feats_shape: tuple[int, int]) -> Head:
    exp = json.loads((Path(run_dir) / "experiment.json").read_text())
    ck = Path(run_dir) / "checkpoint.pt"
    if hashlib.sha256(ck.read_bytes()).hexdigest() != exp["checkpoint_hash"]:
        raise RuntimeError(f"{run_dir}: checkpoint hash mismatch")
    m = Head(feats_shape[0], feats_shape[1], n_corpora=len(exp["corpora"]) if exp["mode"] == "dann" else 0)
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    return m.eval()


def score(model: Head, feats: np.ndarray, ids=None, embed: bool = False, bs: int = 512) -> np.ndarray:
    ids = np.arange(len(feats)) if ids is None else ids
    out = []
    with torch.inference_mode():
        for s in range(0, len(ids), bs):
            x = torch.from_numpy(np.asarray(feats[ids[s:s + bs]], np.float32))
            out.append((model.embed(x) if embed else model(x)[0]).numpy())
    return np.concatenate(out) if out else np.zeros(0)
