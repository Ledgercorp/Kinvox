"""Spoofing-aware speaker verification (SASV) prototypes for Kinvox.

The question is "is this bona fide speech of the CLAIMED person?", so a trial is (test clip,
claimed speaker) and the only positive class is target bona fide. Negatives are non-target
bona fide (impostors), target spoofs (clones of the claimed person) and non-target spoofs.

Three systems are compared on the same trials:
    cascade        speaker cosine >= tau_spk AND fused CM P(spoof) < tau_cm (what the product does)
    score-level    logistic regression on [TitaNet cosine, Resemblyzer cosine, CM logits...],
                   i.e. the SASV 2022 baseline idea of fusing scores with a learned rule
    embedding      a small MLP on [e_test * e_enrol, |e_test - e_enrol| (TitaNet), PCA-reduced
                   layer-weighted WavLM statistics of the test clip]: one spoof-aware score, in
                   the spirit of SASV2's single spoof-aware embedding, but built on frozen
                   encoders because VoxCeleb/ASVspoof training data is unavailable here.
Both learned systems are fitted on TRAIN (train-fit) trials only and scored on CALIB trials.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn

POS, NT_BONA, T_SPOOF, NT_SPOOF = "target_bonafide", "nontarget_bonafide", "target_spoof", "nontarget_spoof"


@dataclass
class Trials:
    row: np.ndarray       # bank row of the test window
    claimed: list[str]
    kind: list[str]
    speaker_of_test: list[str | None]


def build_trials(index: list[dict], enrolled: set[str], rows: np.ndarray, enroll_files: dict[str, list[str]],
                 nontarget_per_row: int = 2, seed: int = 0) -> Trials:
    rng = np.random.default_rng(seed)
    enrolled_l = sorted(enrolled)
    enroll_names = {s: set(fs) for s, fs in enroll_files.items()}
    R, C, K, S = [], [], [], []
    for i in rows:
        r = index[i]
        spk = r.get("speaker")
        name = r.get("path", "").rsplit("/", 1)[-1]
        if spk in enroll_names and name in enroll_names[spk]:
            continue  # enrolment audio is never a trial
        if spk in enrolled:
            R.append(i); C.append(spk); S.append(spk)
            K.append(POS if r["label"] == "bonafide" else T_SPOOF)
        others = [s for s in enrolled_l if s != spk]
        for s in rng.choice(others, size=min(nontarget_per_row, len(others)), replace=False) if others else []:
            R.append(i); C.append(str(s)); S.append(spk)
            K.append(NT_BONA if r["label"] == "bonafide" else NT_SPOOF)
    return Trials(np.array(R, dtype=np.int64), C, K, S)


def cosine_scores(emb: np.ndarray, enroll: dict[str, np.ndarray], t: Trials) -> np.ndarray:
    e = emb[t.row]
    e = e / (np.linalg.norm(e, axis=1, keepdims=True) + 1e-9)
    E = np.stack([enroll[c] for c in t.claimed])
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return (e * E).sum(1)


class EmbeddingSASV(nn.Module):
    def __init__(self, spk_dim: int, ssl_dim: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2 * spk_dim + ssl_dim, hidden), nn.GELU(), nn.Dropout(0.3), nn.Linear(hidden, 1))

    def forward(self, e_test, e_enrol, ssl):
        e_test = nn.functional.normalize(e_test, dim=-1)
        e_enrol = nn.functional.normalize(e_enrol, dim=-1)
        return self.net(torch.cat([e_test * e_enrol, (e_test - e_enrol).abs(), ssl], -1)).squeeze(-1)


def fit_embedding_sasv(e_test, e_enrol, ssl, y, epochs: int = 30, seed: int = 0) -> EmbeddingSASV:
    torch.manual_seed(seed)
    m = EmbeddingSASV(e_test.shape[1], ssl.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-3)
    X = [torch.from_numpy(np.asarray(a, np.float32)) for a in (e_test, e_enrol, ssl)]
    Y = torch.from_numpy(np.asarray(y, np.float32))
    pw = torch.tensor(float((1 - Y).sum() / max(1.0, float(Y.sum()))))
    lossf = nn.BCEWithLogitsLoss(pos_weight=pw)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        m.train()
        perm = torch.randperm(len(Y), generator=g)
        for s in range(0, len(Y), 256):
            b = perm[s:s + 256]
            opt.zero_grad()
            lossf(m(X[0][b], X[1][b], X[2][b]), Y[b]).backward()
            opt.step()
    m.eval()
    return m
