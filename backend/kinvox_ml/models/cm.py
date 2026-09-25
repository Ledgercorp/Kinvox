"""Kinvox-CM detector architectures. Output is one logit per clip: > 0 means "spoof".

    LCNN          spectral family: LFCC front end + light CNN with max-feature-map activations
                  (Lavrentyeva et al. 2019), attentive statistics pooling over time.
    RawResNet     raw-waveform family: a learned (unconstrained) strided conv front end, not a
                  sinc filterbank, then residual blocks with squeeze-excitation and attentive
                  statistics pooling. Deliberately not RawNet2/AASIST's sinc layer, so its first
                  layer is free to learn non-band-pass features; trained on Kinvox data only.
    SSLHead       SSL family: a learned softmax weighting over the pooled WavLM-Large layers
                  (0..12, [mean, std] per layer) followed by a small MLP. The encoder is frozen.

All three are small enough to train on 4 CPU cores in well under an hour on ~10k windows.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..features.lfcc import LFCC


class AttentiveStatsPool(nn.Module):
    def __init__(self, dim: int, hidden: int = 64):
        super().__init__()
        self.att = nn.Sequential(nn.Conv1d(dim, hidden, 1), nn.Tanh(), nn.Conv1d(hidden, dim, 1))

    def forward(self, x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, C, T); mask: (B, T) True where valid
        w = self.att(x)
        if mask is not None:
            w = w.masked_fill(~mask[:, None, :], -1e4)
        w = torch.softmax(w, dim=-1)
        mu = (x * w).sum(-1)
        sd = ((x ** 2 * w).sum(-1) - mu ** 2).clamp(min=1e-6).sqrt()
        return torch.cat([mu, sd], dim=1)


class MFM(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return torch.maximum(a, b)


def _frame_mask(lengths: torch.Tensor | None, n_frames: int, hop: int) -> torch.Tensor | None:
    if lengths is None:
        return None
    frames = torch.clamp((lengths + hop - 1) // hop, max=n_frames)
    return torch.arange(n_frames, device=lengths.device)[None, :] < frames[:, None]


class LCNN(nn.Module):
    family = {"model_family": "lfcc-lcnn", "representation_family": "cepstral-linear", "training_dataset_family": "kinvox-p5"}

    def __init__(self, dropout: float = 0.5):
        super().__init__()
        self.front = LFCC()
        c = lambda i, o, k: nn.Conv2d(i, o, k, padding=k // 2)
        self.body = nn.Sequential(
            c(1, 64, 5), MFM(), nn.MaxPool2d((2, 2)),
            c(32, 64, 1), MFM(), nn.BatchNorm2d(32),
            c(32, 96, 3), MFM(), nn.MaxPool2d((2, 1)), nn.BatchNorm2d(48),
            c(48, 96, 1), MFM(), nn.BatchNorm2d(48),
            c(48, 128, 3), MFM(), nn.MaxPool2d((2, 1)),
            c(64, 128, 1), MFM(), nn.BatchNorm2d(64),
            c(64, 64, 3), MFM(), nn.BatchNorm2d(32),
            c(32, 64, 1), MFM(), nn.BatchNorm2d(32),
            c(32, 64, 3), MFM(), nn.MaxPool2d((2, 1)),
        )
        feat = 32 * (60 // 16)
        self.pool = AttentiveStatsPool(feat)
        self.head = nn.Sequential(nn.Linear(2 * feat, 160), MFM(), nn.Dropout(dropout), nn.Linear(80, 1))

    def forward(self, wav: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = self.front(wav)  # (B, 60, T)
        x = (x - x.mean(-1, keepdim=True)) / (x.std(-1, keepdim=True) + 1e-5)
        x = self.body(x[:, None])  # (B, 32, 60/16, T)
        b, ch, f, t = x.shape
        x = x.reshape(b, ch * f, t)
        return self.head(self.pool(x, _frame_mask(lengths, t, self.front.hop * 2))).squeeze(-1)


class SEResBlock(nn.Module):
    def __init__(self, i: int, o: int, pool: int = 3):
        super().__init__()
        self.c1 = nn.Conv1d(i, o, 3, padding=1)
        self.b1 = nn.BatchNorm1d(o)
        self.c2 = nn.Conv1d(o, o, 3, padding=1)
        self.b2 = nn.BatchNorm1d(o)
        self.skip = nn.Conv1d(i, o, 1) if i != o else nn.Identity()
        self.se = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Conv1d(o, o // 8, 1), nn.ReLU(), nn.Conv1d(o // 8, o, 1), nn.Sigmoid())
        self.pool = nn.MaxPool1d(pool)

    def forward(self, x):
        y = F.leaky_relu(self.b1(self.c1(x)), 0.3)
        y = self.b2(self.c2(y))
        y = y * self.se(y)
        return self.pool(F.leaky_relu(y + self.skip(x), 0.3))


class RawResNet(nn.Module):
    family = {"model_family": "raw-resnet-se", "representation_family": "raw-waveform-learned", "training_dataset_family": "kinvox-p5"}

    def __init__(self, dropout: float = 0.3):
        super().__init__()
        self.front = nn.Sequential(nn.Conv1d(1, 48, 129, stride=16, padding=64), nn.BatchNorm1d(48), nn.LeakyReLU(0.3), nn.MaxPool1d(2))
        self.blocks = nn.Sequential(SEResBlock(48, 64), SEResBlock(64, 96), SEResBlock(96, 128), SEResBlock(128, 128, pool=2))
        self.pool = AttentiveStatsPool(128)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(256, 64), nn.LeakyReLU(0.3), nn.Linear(64, 1))
        self.stride = 16 * 2 * 3 * 3 * 3 * 2

    def forward(self, wav: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        x = wav[:, None] / (wav.abs().amax(-1, keepdim=True)[:, None] + 1e-5)
        x = self.blocks(self.front(x))
        return self.head(self.pool(x, _frame_mask(lengths, x.shape[-1], self.stride))).squeeze(-1)


class SSLHead(nn.Module):
    family = {"model_family": "wavlm-large-frozen+mlp", "representation_family": "ssl-wavlm", "training_dataset_family": "kinvox-p5"}

    def __init__(self, n_layers: int = 13, dim: int = 2048, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.layer_logits = nn.Parameter(torch.zeros(n_layers))
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        # feats: (B, n_layers, dim)
        w = torch.softmax(self.layer_logits, 0)
        x = (feats * w[None, :, None]).sum(1)
        return self.mlp(self.norm(x)).squeeze(-1)


ARCHS = {"lcnn": LCNN, "rawresnet": RawResNet, "sslhead": SSLHead}


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
