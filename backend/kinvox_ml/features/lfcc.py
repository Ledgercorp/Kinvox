"""Linear-frequency cepstral coefficients (Sahidullah et al. 2015; the ASVspoof 2019 baseline
front end), written for Kinvox from the published definition: 20 ms Hann frames, 10 ms hop,
512-point FFT, 20 linearly spaced triangular filters, log energies, DCT-II to 20 coefficients,
plus deltas and delta-deltas -> 60 x T. Implemented in torch so it runs inside the model and
needs no cache. (Not copied from the NII sandbox, whose licence is BSD-3 but whose neighbouring
metric code is CC BY-NC-SA.)
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def _linear_filterbank(n_filters: int, n_fft: int, sr: int) -> torch.Tensor:
    freqs = torch.linspace(0, sr / 2, n_fft // 2 + 1)
    edges = torch.linspace(0, sr / 2, n_filters + 2)
    fb = torch.zeros(n_filters, len(freqs))
    for i in range(n_filters):
        lo, c, hi = edges[i], edges[i + 1], edges[i + 2]
        up = (freqs - lo) / (c - lo)
        down = (hi - freqs) / (hi - c)
        fb[i] = torch.clamp(torch.minimum(up, down), min=0)
    return fb


def _dct_matrix(n_in: int, n_out: int) -> torch.Tensor:
    n = torch.arange(n_in).float()
    k = torch.arange(n_out).float()[:, None]
    m = torch.cos(math.pi / n_in * (n + 0.5) * k) * math.sqrt(2.0 / n_in)
    m[0] /= math.sqrt(2.0)
    return m


def _delta(x: torch.Tensor, width: int = 2) -> torch.Tensor:
    # x: (B, C, T); regression deltas over +-width frames
    pad = torch.nn.functional.pad(x, (width, width), mode="replicate")
    num = sum(n * (pad[..., width + n:pad.shape[-1] - width + n] - pad[..., width - n:pad.shape[-1] - width - n]) for n in range(1, width + 1))
    return num / (2 * sum(n * n for n in range(1, width + 1)))


class LFCC(nn.Module):
    def __init__(self, sr: int = 16000, n_fft: int = 512, win_ms: float = 20, hop_ms: float = 10, n_filters: int = 20, n_ceps: int = 20):
        super().__init__()
        self.n_fft, self.win, self.hop = n_fft, int(sr * win_ms / 1000), int(sr * hop_ms / 1000)
        self.register_buffer("window", torch.hann_window(self.win), persistent=False)
        self.register_buffer("fb", _linear_filterbank(n_filters, n_fft, sr), persistent=False)
        self.register_buffer("dct", _dct_matrix(n_filters, n_ceps), persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        # wav: (B, N) -> (B, 3 * n_ceps, T)
        spec = torch.stft(wav, self.n_fft, self.hop, self.win, self.window, return_complex=True, center=True).abs() ** 2
        e = torch.log(torch.einsum("fk,bkt->bft", self.fb, spec) + 1e-8)
        c = torch.einsum("cf,bft->bct", self.dct, e)
        d1 = _delta(c)
        d2 = _delta(d1)
        return torch.cat([c, d1, d2], dim=1)
