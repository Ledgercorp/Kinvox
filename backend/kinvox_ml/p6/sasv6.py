"""Spoofing-aware speaker verification (SASV) comparison, Phase 6.

    python -m kinvox_ml.p6.sasv6 study <run_dir>     # -> docs/eval/phase6/sasv.json

A trial is (test window, claimed speaker). Positive: target bona fide. Negatives: non-target bona
fide, target spoof (a clone of the claimed speaker). Learned systems fit on TRAIN trials (TRAIN
speakers, TRAIN families), then are scored on CALIB trials (calib-b reported, calib-a for thresholds).

    cascade      AS-norm >= tau_spk AND cm_llr < tau_cm           (the product rule)
    score_lr     logistic regression on [AS-norm, cm_llr] with sign constraints (speaker weight >= 0,
                 spoof weight <= 0), plus the cascade's spoof veto
    embedding    MLP on [x*e, |x-e|] of TitaNet + the CM head embedding of the test window
    multitask    one MLP, two outputs (SASV target and spoof) sharing a trunk, trained jointly;
                 decision = SASV output AND spoof veto
Monotonic safety: every system keeps a hard veto `cm_llr >= tau_cm -> reject`. Speaker similarity can
never cancel strong spoof evidence; it can only reject more.
Thresholds: each system's accept threshold gives the same target-bona-fide rejection on calib-a as the
cascade, so systems are compared at equal user cost.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from ..evaluation.metrics import rate, speaker_compromise
from ..registry import BACKEND
from .bank6 import Bank6
from .heads import load_head, score
from .pipeline6 import _feats, llr_of, platt
from .speaker6 import half, load_enrol, scores as spk_scores, trials as spk_trials

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"


def _train_trials(b: Bank6, en: dict, seed: int = 1) -> dict:
    """Trials on the TRAIN bank: TRAIN speakers enrolled (split == train)."""
    en_t = {k: {**v, "split": "calib"} for k, v in en.items() if v["split"] == "train"}  # reuse trials() on the train split
    return spk_trials(b, en_t, seed=seed), en_t


class MT(nn.Module):
    def __init__(self, d: int, two: bool):
        super().__init__()
        self.trunk = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 128), nn.GELU(), nn.Dropout(0.2), nn.Linear(128, 64), nn.GELU())
        self.sasv = nn.Linear(64, 1)
        self.spoof = nn.Linear(64, 1) if two else None

    def forward(self, x):
        h = self.trunk(x)
        return self.sasv(h).squeeze(-1), (self.spoof(h).squeeze(-1) if self.spoof is not None else None)


def _fit_mlp(X, y_sasv, y_spoof, two: bool, seed: int = 0, epochs: int = 30) -> MT:
    torch.manual_seed(seed)
    m = MT(X.shape[1], two)
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=0.01)
    Xt, ys, yp = torch.tensor(X, dtype=torch.float32), torch.tensor(y_sasv, dtype=torch.float32), torch.tensor(y_spoof, dtype=torch.float32)
    pw = torch.tensor((len(ys) - ys.sum()) / max(1, ys.sum()))
    for _ in range(epochs):
        perm = torch.randperm(len(Xt))
        for i in range(0, len(Xt), 256):
            j = perm[i:i + 256]
            a, b = m(Xt[j])
            loss = nn.functional.binary_cross_entropy_with_logits(a, ys[j], pos_weight=pw)
            if two:
                loss = loss + nn.functional.binary_cross_entropy_with_logits(b, yp[j])
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


def _pair_feats(sc: dict, E_cm: np.ndarray) -> np.ndarray:
    return np.hstack([sc["X"] * sc["E"], np.abs(sc["X"] - sc["E"]), E_cm])


def study(run_dir: str, out: str = "sasv.json") -> Path:
    from sklearn.linear_model import LogisticRegression

    run_dir = Path(run_dir)
    exp = json.loads((run_dir / "experiment.json").read_text())
    bb = exp["backbone"]
    en, coh, en_hash = load_enrol()
    cb, tb = Bank6("calib"), Bank6("train")
    cf, tf = _feats("calib", bb), _feats("train", bb)
    model = load_head(run_dir, cf.shape[1:])
    s_c = score(model, cf)
    yc = np.array([r["label"] != "bonafide" for r in cb.index])
    sub = np.array([r["sub_split"] for r in cb.index])
    cal = dict(zip("ab", platt(s_c[sub == "calib-a"], yc[sub == "calib-a"])))
    llr_c = llr_of(s_c, cal)
    tau_cm = float(np.quantile(llr_c[(sub == "calib-b") & ~yc], 0.95, method="higher"))
    # CALIB trials
    t = spk_trials(cb, en)
    sc = spk_scores(cb, t, en, coh)
    cm = llr_c[t["row"]]
    E_cm = score(model, cf, embed=True)[t["row"]]
    halfs = np.array([half(c) for c in t["claimed"]])
    kind = t["kind"]
    group = np.array([cb.index[i]["group"] for i in t["row"]])
    # TRAIN trials (fit learned systems)
    if not (tb.dir / "titanet.npy").exists():
        raise SystemExit("run: python -m kinvox_ml.p6.speaker6 embed train")
    tt, en_t = _train_trials(tb, en)
    sct = spk_scores(tb, tt, en_t, coh)
    cmt = llr_of(score(model, tf)[tt["row"]], cal)
    E_cmt = score(model, tf, embed=True)[tt["row"]]
    kt = tt["kind"]
    y_t = (kt == "target").astype(int)
    lr = LogisticRegression(max_iter=2000).fit(np.column_stack([sct["asnorm"], cmt]), y_t)
    w = lr.coef_[0].copy()
    w[0], w[1] = max(w[0], 0.0), min(w[1], 0.0)          # sign constraints
    s_lr = sc["asnorm"] * w[0] + cm * w[1] + lr.intercept_[0]
    Xt, Xc = _pair_feats(sct, E_cmt), _pair_feats(sc, E_cm)
    emb = _fit_mlp(Xt, y_t, (kt == "target_spoof").astype(int), two=False)
    mt = _fit_mlp(Xt, y_t, (kt == "target_spoof").astype(int), two=True)
    with torch.no_grad():
        s_emb = emb(torch.tensor(Xc, dtype=torch.float32))[0].numpy()
        s_mt = mt(torch.tensor(Xc, dtype=torch.float32))[0].numpy()
    veto = cm >= tau_cm
    fit, test = halfs == "calib-a", halfs == "calib-b"
    clean = group == "clean"
    tau_spk = float(np.quantile(sc["asnorm"][fit & clean & (kind == "nontarget")], 0.99, method="higher"))
    cascade_acc = (sc["asnorm"] >= tau_spk) & ~veto
    frr_target = float(1 - cascade_acc[fit & (kind == "target")].mean())
    systems = {"cascade": cascade_acc}
    for name, s in (("score_lr", s_lr), ("embedding", s_emb), ("multitask", s_mt)):
        thr = float(np.quantile(s[fit & (kind == "target")], frr_target))
        systems[name] = (s >= thr) & ~veto
        systems[name + "_no_veto"] = s >= thr
    res = {"run": exp["experiment_id"], "tau_cm_llr": tau_cm, "tau_spk_asnorm": tau_spk, "score_lr_weights": [float(x) for x in w],
           "train_trials": {k: int((kt == k).sum()) for k in ("target", "nontarget", "target_spoof")},
           "calib_b_trials": {k: int((test & (kind == k)).sum()) for k in ("target", "nontarget", "target_spoof")}, "systems": {}}
    for name, acc in systems.items():
        r = {}
        for k, lab in (("target", "FRR"), ("nontarget", "FAR"), ("target_spoof", "clone_acceptance")):
            m = test & (kind == k)
            n_acc = int(acc[m].sum())
            r[lab] = rate(int(m.sum()) - n_acc, int(m.sum())) if k == "target" else rate(n_acc, int(m.sum()))
        m = test & (kind == "target_spoof")
        r["clone_speaker_compromise"] = speaker_compromise(acc[m], [t["claimed"][i] for i in np.where(m)[0]])
        r["by_group_clone_acceptance"] = {g: rate(int(acc[m & (group == g)].sum()), int((m & (group == g)).sum())) for g in sorted(set(group[m]))}
        res["systems"][name] = r
    # monotonic-safety check: among strong-spoof trials, does any system accept?
    strong = test & veto
    res["monotonic_safety"] = {name: int(acc[strong].sum()) for name, acc in systems.items()}
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / out
    p.write_text(json.dumps(res, indent=1, default=float))
    return p


if __name__ == "__main__":
    if sys.argv[1] == "study":
        print(study(sys.argv[2], *sys.argv[3:]))
