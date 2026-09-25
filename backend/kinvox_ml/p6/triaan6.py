"""TriAAN-VC any-to-any voice conversion (Park & Kim, ICASSP 2023), candidate held-out cloner.

Source: github.com/winddori2002/TriAAN-VC (main 5ad15a9), MIT. Weights: GitHub release v1.0 assets
model-cpc-split.pth + cpc.pt; the ParallelWaveGAN vocoder.pkl is byte-identical to VQMIVC's
checkpoint-3000000steps.pkl (same config.yml / stats.h5 hashes), so it is loaded from there.
Architecture family "triple-adaptive-attention-vc" (CPC features, attention-based adaptive
normalisation), vocoder family "parallel-wavegan": neither appears in development.

Before the freeze only `capability_check` may run (TRAIN speakers, audio kept in memory, never
CM-scored). `convert` requires the Phase 6 freeze.
"""

from __future__ import annotations

import hashlib
import json
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path("/home/user/oss/TriAAN-VC")
WEIGHTS = Path("/home/user/tts_models/triaan")
VOC = Path("/home/user/tts_models/vqmivc")
SR = 16000


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class TriAAN:
    def __init__(self):
        import scipy.signal
        import torch
        import yaml

        if not hasattr(scipy.signal, "kaiser"):
            scipy.signal.kaiser = scipy.signal.windows.kaiser
        if "torchaudio" not in sys.modules:  # only MFCC encoders and file loading use it; the CPC encoder does not
            ta = types.ModuleType("torchaudio")
            ta.transforms = types.SimpleNamespace(MFCC=None)
            sys.modules["torchaudio"] = ta
        for p in (str(REPO), "/home/user/oss/VQMIVC/ParallelWaveGAN"):
            if p not in sys.path:
                sys.path.insert(0, p)
        from model import TriAANVC
        from parallel_wavegan.utils import load_model
        from src.cpc import load_cpc

        cfg = yaml.safe_load(open(REPO / "config" / "base.yaml"))
        self.torch = torch
        self.model = TriAANVC(_Cfg(cfg["model"]["encoder"]), _Cfg(cfg["model"]["decoder"]))
        ck = torch.load(WEIGHTS / "model-cpc-split.pth", map_location="cpu")
        self.model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        self.model.eval()
        self.cpc = load_cpc(str(WEIGHTS / "cpc.pt")).eval()
        st = np.load(REPO / "base_data" / "mel_stats.npy")
        self.mean, self.std = st[0][:, None], st[1][:, None]
        vcfg = yaml.load(open(VOC / "config.yml"), Loader=yaml.Loader)
        self.voc = load_model(str(VOC / "checkpoint-3000000steps.pkl"), vcfg, stats=str(VOC / "stats.h5"))
        self.voc.remove_weight_norm()
        self.voc.eval()
        self.setting = cfg["setting"]

    def _feats(self, wav: np.ndarray):
        import librosa
        import pyworld as pw

        s = self.setting
        wav = np.asarray(wav, np.float64)
        wav, _ = librosa.effects.trim(y=wav, top_db=s["top_db"])
        peak = np.abs(wav).max()
        if peak > 1.0:
            wav = wav / peak
        spc = np.abs(librosa.stft(wav.astype(np.float32), n_fft=s["n_fft"], hop_length=s["n_shift"], win_length=s["win_length"],
                                  window=s["window"], center=True, pad_mode="reflect")).T
        mel = np.log10(np.maximum(1e-10, spc @ librosa.filters.mel(sr=SR, n_fft=s["n_fft"], n_mels=s["n_mels"], fmin=s["fmin"], fmax=s["fmax"]).T))
        f0, t = pw.dio(wav, SR, frame_period=s["n_shift"] / SR * 1000)
        f0 = pw.stonemask(wav, f0, t, SR)[: mel.shape[0]].astype(np.float32)
        lf0 = f0.copy()
        nz = np.nonzero(f0)
        lf0[nz] = np.log(f0[nz])
        if len(nz[0]):
            m, sd = lf0[nz].mean(), lf0[nz].std()
            lf0[nz] = (lf0[nz] - m) / (sd + 1e-8) if sd else lf0[nz] - m
        return wav.astype(np.float32), mel, lf0

    def _cpc(self, wav: np.ndarray):
        t = self.torch
        with t.no_grad():
            return self.cpc(t.from_numpy(wav)[None, None].float(), None)[0].transpose(1, 2)

    def _convert(self, source: np.ndarray, references: list[np.ndarray]) -> np.ndarray:
        t = self.torch
        s_wav, _, s_lf0 = self._feats(source)
        r_wav = np.concatenate([self._feats(r)[0] for r in references])
        with t.no_grad():
            out = self.model(self._cpc(s_wav), t.from_numpy(s_lf0)[None], self._cpc(r_wav))
            mel = out.squeeze(0).cpu().numpy().T * (self.std.squeeze(1) + 1e-8) + self.mean.squeeze(1)
            wav = self.voc.inference(t.from_numpy(mel).float(), normalize_before=True).view(-1)
        return wav.cpu().numpy().astype(np.float32)

    def convert(self, source: np.ndarray, references: list[np.ndarray]) -> np.ndarray:
        from .freeze6 import require_frozen

        require_frozen()
        return self._convert(source, references)


class _Cfg(dict):
    __getattr__ = dict.get


if __name__ == "__main__":
    print("use: python -m kinvox_ml.p6.capability6 triaan_vc")
