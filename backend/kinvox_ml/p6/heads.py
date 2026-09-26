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
    """softmax layer weights -> LayerNorm -> [optional bottleneck projection] -> MLP embedding -> logit.
    With a bottleneck the corpus adversary (GRL) is attached to the PROJECTION, the learned
    representation between the frozen backbone and the classifier; without one, to the embedding."""

    def __init__(self, n_layers: int, dim2: int, n_corpora: int = 0, hidden: int = 256, emb: int = 128, dropout: float = 0.3, bottleneck: int = 0):
        super().__init__()
        self.layer_w = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim2)
        self.proj = nn.Sequential(nn.Linear(dim2, bottleneck), nn.GELU()) if bottleneck else None
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(bottleneck or dim2, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, emb), nn.GELU())
        self.out = nn.Linear(emb, 1)
        self.corpus = nn.Linear(bottleneck if bottleneck else emb, n_corpora) if n_corpora else None
        self.family = {"model_family": "frozen-backbone+mlp-head" + ("+bottleneck" if bottleneck else ""), "representation_family": "ssl-or-asr-encoder",
                       "training_dataset_family": "kinvox-p6"}

    def project(self, x):
        w = torch.softmax(self.layer_w, 0)
        h = self.norm((x * w[None, :, None]).sum(1))
        return self.proj(h) if self.proj is not None else h

    def embed(self, x):
        return self.mlp(self.project(x))

    def forward(self, x, lam: float = 0.0):
        p = self.project(x)
        e = self.mlp(p)
        z = self.out(e).squeeze(-1)
        if self.corpus is None:
            return z, None
        return z, self.corpus(GradReverse.apply(p if self.proj is not None else e, lam))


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


ADVERSARIAL = ("dann", "proj_dann", "matched_proj_dann")
MATCHED = ("matched", "matched_plus", "matched_proj_dann")
MODES = ("plain", "balanced", "dann", "groupdro", "proj_dann", "matched", "matched_plus", "matched_proj_dann")


class _Feats:
    """Row-indexed access over several feature memmaps concatenated logically."""

    def __init__(self, parts):
        self.parts, lo = [], 0
        for f in parts:
            self.parts.append((f, lo, lo + len(f)))
            lo += len(f)
        self.shape = (lo,) + tuple(parts[0].shape[1:])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, ids):
        ids = np.asarray(ids)
        out = np.empty((len(ids),) + self.shape[1:], np.float32)
        for f, lo, hi in self.parts:
            m = (ids >= lo) & (ids < hi)
            if m.any():
                out[m] = np.asarray(f[ids[m] - lo], np.float32)
        return out


def train_head(bank, feats: np.ndarray, cfg: dict, extra: list | None = None) -> tuple[Path, Head]:
    """bank: Bank6 (index rows), feats: (N, L, 2D) memmap; extra: [(Bank6, feats), ...] further banks
    (the matched-pair bank). Returns run dir and trained model.

    Modes  plain / balanced / dann / groupdro   regular TRAIN rows (rows carrying a pair_id are ignored)
           proj_dann                            balanced + bottleneck projection + GRL corpus adversary on the projection
           matched                              matched pairs only, both members of a pair in every batch
           matched_plus                         half of each batch matched pairs, half balanced regular rows
           matched_proj_dann                    matched_plus + bottleneck projection + adversary on the projection
    The corpus adversary predicts the RECORDING corpus of bona fide rows and the TARGET corpus of
    spoof rows; spoof rows without a known target corpus are masked out of the adversarial loss (the
    first version used a "synthetic" class, which equals the spoof label and made the reversal
    remove spoof information)."""
    t0 = time.time()
    seed = int(cfg.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(int(cfg.get("threads", 4)))
    mode = cfg.get("mode", "plain")
    assert mode in MODES, mode
    banks = [(bank, feats)] + list(extra or [])
    idx = [r for b, _ in banks for r in b.index]
    feats = _Feats([f for _, f in banks])
    y = np.array([0 if r["label"] == "bonafide" else 1 for r in idx], np.float32)
    allowed = set(cfg.get("commercial_states", ["true"]))
    exclude_corpora = set(cfg.get("exclude_corpora", []))
    share = cfg.get("max_constructed_share", MAX_CONSTRUCTED_SHARE)

    def ok(r):
        if r.get("commercial_safe", "unknown") not in allowed:
            return False
        if r["label"] == "bonafide" and r.get("corpus") in exclude_corpora:
            return False
        if r["label"] != "bonafide" and cfg.get("exclude_generators") and r.get("generator") in cfg["exclude_generators"]:
            return False
        return True

    is_pair = np.array([bool(r.get("pair_id")) for r in idx])
    reg_fit = cap_constructed([i for i, r in enumerate(idx) if r["sub_split"] == "train-fit" and ok(r) and not is_pair[i]], idx, share)
    reg_val = cap_constructed([i for i, r in enumerate(idx) if r["sub_split"] == "train-val" and ok(r) and not is_pair[i]], idx, share)
    pair_fit = np.array([i for i, r in enumerate(idx) if r["sub_split"] == "train-fit" and ok(r) and is_pair[i]], np.int64)
    pair_val = np.array([i for i, r in enumerate(idx) if r["sub_split"] == "train-val" and ok(r) and is_pair[i]], np.int64)
    if mode in MATCHED and not len(pair_fit):
        raise ValueError("matched modes need the matched-pair bank")
    if mode == "matched":
        fit, val = pair_fit, pair_val
    elif mode in MATCHED:
        fit, val = np.concatenate([reg_fit, pair_fit]), np.concatenate([reg_val, pair_val])
    else:
        fit, val = reg_fit, reg_val
    units = {}
    for i in pair_fit:
        units.setdefault((idx[i]["pair_id"], idx[i]["condition"]), []).append(i)
    units = [sorted(v) for v in units.values() if len(v) == 2]

    def corpus_of(r):
        c = r.get("corpus") if r["label"] == "bonafide" else r.get("target_corpus")
        return c if c and c != "synthetic" else None
    corpora = sorted({c for r in idx for c in [corpus_of(r)] if c})
    cid = np.array([corpora.index(corpus_of(r)) if corpus_of(r) else -1 for r in idx])
    grp = np.array([(corpus_of(r) or "synthetic") + "|" + r["label"] for r in idx])
    L, D = feats.shape[1], feats.shape[2]
    bottleneck = int(cfg.get("bottleneck", 256 if "proj" in mode else 0))
    adversarial = mode in ADVERSARIAL
    model = Head(L, D, n_corpora=len(corpora) if adversarial else 0, bottleneck=bottleneck)
    init_hash = _state_hash(model)
    opt = torch.optim.AdamW(model.parameters(), lr=float(cfg.get("lr", 1e-3)), weight_decay=float(cfg.get("weight_decay", 0.01)))
    pos = max(1.0, y[fit].sum())
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((len(fit) - pos) / pos), reduction="none")
    bs, epochs, patience = int(cfg.get("batch_size", 64)), int(cfg.get("max_epochs", 40)), int(cfg.get("patience", 6))
    groups = sorted(set(grp[fit]))
    reg_p = balanced_weights(reg_fit, grp, idx, share) if (mode in ("balanced", "dann", "groupdro", "proj_dann", "matched_plus", "matched_proj_dann") and len(reg_fit)) else None
    q = np.ones(len(groups)) / len(groups)
    X = lambda ids: torch.from_numpy(feats[ids])
    out = RUNS6 / cfg["experiment_id"]
    out.mkdir(parents=True, exist_ok=True)

    def batches():
        if mode == "matched":
            order = rng.permutation(len(units))
            for s in range(0, len(order), bs // 2):
                yield np.sort(np.concatenate([units[k] for k in order[s:s + bs // 2]]))
        elif mode in MATCHED:
            order = rng.permutation(len(units))
            for s in range(0, len(order), bs // 4):
                reg = rng.choice(reg_fit, size=max(1, bs // 2), replace=True, p=reg_p)
                yield np.sort(np.concatenate([np.concatenate([units[k] for k in order[s:s + bs // 4]]), reg]))
        else:
            order = rng.choice(fit, size=len(fit), replace=reg_p is not None, p=reg_p)
            for s in range(0, len(order), bs):
                yield np.sort(order[s:s + bs])

    best, best_ep, bad, hist = float("inf"), -1, 0, []
    for ep in range(epochs):
        model.train()
        lam = float(cfg.get("dann_lambda", 0.3)) * min(1.0, ep / 5.0)
        tot, n_seen = 0.0, 0
        for ids in batches():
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
                known = torch.from_numpy(cid[ids] >= 0)
                if known.any():
                    loss = loss + nn.functional.cross_entropy(c[known], torch.from_numpy(cid[ids][cid[ids] >= 0]))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach()) * len(ids)
            n_seen += len(ids)
        model.eval()
        with torch.inference_mode():
            zv = torch.cat([model(X(val[s:s + 512]))[0] for s in range(0, len(val), 512)])
        vl = float(lossf(zv, torch.from_numpy(y[val])).mean())
        ve = eer(zv.numpy()[y[val] == 0], zv.numpy()[y[val] == 1])
        hist.append({"epoch": ep, "train_loss": round(tot / max(1, n_seen), 4), "val_loss": round(vl, 4), "val_eer": round(ve, 4)})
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
           "bottleneck": bottleneck, "adversarial": adversarial, "adversary_attached_to": ("projection" if bottleneck else "embedding") if adversarial else None,
           "initialization": {"type": "torch default", "state_sha256": init_hash}, "train_windows": int(len(fit)), "val_windows": int(len(val)),
           "train_spoof_windows": int(y[fit].sum()), "matched_pair_units": len(units) if mode in MATCHED else 0, "corpora": corpora, "groups": groups,
           "bonafide_windows_by_construction": {k: int(sum(1 for i in fit if idx[i]["label"] == "bonafide" and construction(idx[i].get("corpus")) == k))
                                                for k in ("natural-utterance", "constructed-isolated-clips")},
           "trained_generators": sorted({idx[i].get("generator") for i in fit if idx[i]["label"] != "bonafide" and idx[i].get("generator")}),
           "trained_bonafide_corpora": sorted({idx[i].get("corpus") for i in fit if idx[i]["label"] == "bonafide"}),
           "training_commercial_safe": "true" if set(fit_states) == {"true"} else ("false" if "false" in fit_states else "unknown"),
           "bank_index_sha256": {b.meta.get("name", str(k)): b.meta["index_sha256"] for k, (b, _) in enumerate(banks)}, "history": hist, "best_epoch": best_ep,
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
    adversarial = exp.get("adversarial", exp["mode"] == "dann")
    m = Head(feats_shape[0], feats_shape[1], n_corpora=len(exp["corpora"]) if adversarial else 0, bottleneck=int(exp.get("bottleneck", 0)))
    m.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
    return m.eval()


def score(model: Head, feats: np.ndarray, ids=None, embed=False, bs: int = 512) -> np.ndarray:
    """embed=False: spoof logit; True: final embedding; "proj": the learned projection (or the
    layer-weighted normalised backbone statistics when the head has no bottleneck)."""
    ids = np.arange(len(feats)) if ids is None else ids
    out = []
    with torch.inference_mode():
        for s in range(0, len(ids), bs):
            x = torch.from_numpy(np.asarray(feats[ids[s:s + bs]], np.float32))
            out.append((model.project(x) if embed == "proj" else model.embed(x) if embed else model(x)[0]).numpy())
    return np.concatenate(out) if out else np.zeros(0)
