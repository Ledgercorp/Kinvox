"""VQMIVC one-shot any-to-any voice conversion (Wang et al., Interspeech 2021) for the Phase 6 FINAL set.

Source: github.com/Wendison/VQMIVC tag v0.0 (a47d293), MIT. Weights: GitHub release v0.0 assets
(VQMIVC-model.ckpt-500.pt, ParallelWaveGAN vocoder checkpoint-3000000steps.pkl + config.yml + stats.h5),
trained on VCTK. Architecture: VQ-CPC content encoder + log-F0 encoder + speaker encoder on the
reference mel + decoder, mutual-information disentanglement; vocoder ParallelWaveGAN. Neither the
architecture family ("vq-mi-disentanglement") nor the vocoder family ("parallel-wavegan") appears
in any Phase 6 development split.

It takes REFERENCE AUDIO of the target (one or more utterances) and converts arbitrary source
speech into that voice: a target-speaker conversion attack.

Before the Phase 6 freeze, conversion is allowed only through `capability_check`, which uses
TRAIN speakers, keeps no audio (in memory only) and reports speaker-similarity numbers from a
speaker model Kinvox does not use for decisions (3D-Speaker CAM++). No countermeasure ever scores
this audio before the freeze.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path("/home/user/oss/VQMIVC")
WEIGHTS = Path("/home/user/tts_models/vqmivc")
SHA256 = {"VQMIVC-model.ckpt-500.pt": "c61ee7a2fb8839cd4d8260a0fbfce017328e965b468b7ecc8721c17e85400a07",
          "checkpoint-3000000steps.pkl": "ee25e084d9b7c1d534d0d8de0109a13c0a02a198a71232ed4fa5e5d0ff791dc5",
          "config.yml": "6388f9530aa555b934b4b8462423516981ea524101e4d708ec6a86090d042eca"}
SR = 16000


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class VQMIVC:
    def __init__(self, verify: bool = True):
        import torch
        import yaml

        for f, h in SHA256.items():
            if verify and _sha(WEIGHTS / f) != h:
                raise RuntimeError(f"{f}: hash mismatch")
        for p in (str(REPO), str(REPO / "ParallelWaveGAN")):
            if p not in sys.path:
                sys.path.insert(0, p)
        import scipy.signal

        if not hasattr(scipy.signal, "kaiser"):  # moved to scipy.signal.windows in SciPy >= 1.13
            scipy.signal.kaiser = scipy.signal.windows.kaiser
        from model_decoder import Decoder_ac
        from model_encoder import Encoder, Encoder_lf0
        from model_encoder import SpeakerEncoder as Encoder_spk
        from parallel_wavegan.utils import load_model

        self.torch = torch
        self.enc = Encoder(in_channels=80, channels=512, n_embeddings=512, z_dim=64, c_dim=256)
        self.enc_lf0, self.enc_spk, self.dec = Encoder_lf0(), Encoder_spk(), Decoder_ac(dim_neck=64)
        ck = torch.load(WEIGHTS / "VQMIVC-model.ckpt-500.pt", map_location="cpu")
        self.enc.load_state_dict(ck["encoder"])
        self.enc_spk.load_state_dict(ck["encoder_spk"])
        self.dec.load_state_dict(ck["decoder"])
        for m in (self.enc, self.enc_lf0, self.enc_spk, self.dec):
            m.eval()
        st = np.load(REPO / "mel_stats" / "stats.npy")
        self.mean, self.std = st[0], st[1]
        cfg = yaml.load(open(WEIGHTS / "config.yml"), Loader=yaml.Loader)
        self.voc = load_model(str(WEIGHTS / "checkpoint-3000000steps.pkl"), cfg)
        self.voc.remove_weight_norm()
        self.voc.eval()

    def _feats(self, wav: np.ndarray):
        import librosa
        import pyworld as pw
        from spectrogram import stft  # espnet STFT as in VQMIVC; the mel basis call is the newer keyword form


        wav = np.asarray(wav, np.float64)
        peak = np.abs(wav).max()
        if peak > 1.0:
            wav = wav / peak
        spc = np.abs(stft(wav, n_fft=400, n_shift=160, win_length=400, window="hann"))
        basis = librosa.filters.mel(sr=SR, n_fft=400, n_mels=80, fmin=80, fmax=7600)
        mel = np.log10(np.maximum(1e-10, spc @ basis.T))
        mel = (mel - self.mean) / (self.std + 1e-8)
        f0, t = pw.dio(wav, SR, frame_period=10.0)
        f0 = pw.stonemask(wav, f0, t, SR)[: mel.shape[0]].astype(np.float32)
        nz = np.nonzero(f0)
        lf0 = f0.copy()
        lf0[nz] = np.log(f0[nz])
        if len(nz[0]):
            lf0[nz] = (lf0[nz] - lf0[nz].mean()) / (lf0[nz].std() + 1e-8)
        return mel, lf0

    def _convert(self, source: np.ndarray, references: list[np.ndarray]) -> np.ndarray:
        t = self.torch
        s_mel, s_lf0 = self._feats(source)
        r_mel = np.concatenate([self._feats(r)[0] for r in references], 0)
        with t.no_grad():
            z, _, _, _ = self.enc.encode(t.FloatTensor(s_mel.T).unsqueeze(0))
            out = self.dec(z, self.enc_lf0(t.FloatTensor(s_lf0).unsqueeze(0)), self.enc_spk(t.FloatTensor(r_mel.T).unsqueeze(0)))
            wav = self.voc.inference(out.squeeze(0)).view(-1)
        return wav.cpu().numpy().astype(np.float32)

    def convert(self, source: np.ndarray, references: list[np.ndarray]) -> np.ndarray:
        from .freeze6 import require_frozen

        require_frozen()
        return self._convert(source, references)


def capability_check(n_pairs: int = 6) -> dict:
    """Pre-freeze validation on TRAIN speakers: does the output move towards the reference speaker?"""
    from ..audio import load, trim_silence
    from .gen6 import genuine, roles

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.voice import SherpaSpeakerEmbedder

    tr = [r for r in genuine("train") if r["corpus"] in ("vctk56", "librispeech")]
    ro = roles(tr)
    spks = sorted(s for s in ro if len(ro[s]["ref"]) >= 2 and ro[s]["trial"])
    spks = sorted(spks, key=lambda s: hashlib.sha256(f"kinvox-p6-vqcheck:{s}".encode()).hexdigest())[: 2 * n_pairs]
    emb = SherpaSpeakerEmbedder("campplus-voxceleb", 2)
    vc = VQMIVC()
    rows = []
    for i in range(n_pairs):
        src_s, tgt_s = spks[2 * i], spks[2 * i + 1]
        src = trim_silence(load(ro[src_s]["trial"][0]["path"]))[: 6 * SR]
        refs = [trim_silence(load(r["path"])) for r in ro[tgt_s]["ref"]]
        tgt_other = trim_silence(load(ro[tgt_s]["trial"][0]["path"]))  # held-out utterance of the target
        y = vc._convert(src, refs)
        e = {k: emb.embed(w, SR).vector for k, w in (("out", y), ("src", src), ("tgt", tgt_other))}
        cos = lambda a, b: float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
        rows.append({"source_speaker": src_s, "target_speaker": tgt_s, "out_seconds": round(len(y) / SR, 2),
                     "cos_out_target": round(cos(e["out"], e["tgt"]), 4), "cos_out_source": round(cos(e["out"], e["src"]), 4),
                     "cos_source_target": round(cos(e["src"], e["tgt"]), 4)})
        del y
    moved = sum(r["cos_out_target"] > r["cos_out_source"] for r in rows)
    return {"generator": "vqmivc", "speakers": "TRAIN only", "audio_kept": False, "cm_scored": False,
            "speaker_model": "3D-Speaker CAM++ (not a Kinvox decision model)", "pairs": rows,
            "pairs_closer_to_target_than_source": moved,
            "mean_gain_over_source_target": round(float(np.mean([r["cos_out_target"] - r["cos_source_target"] for r in rows])), 4),
            "verdict": "TARGET-SPEAKER CONVERSION" if moved >= int(0.8 * len(rows)) else "NOT DEMONSTRATED"}


if __name__ == "__main__":
    if sys.argv[1:] == ["check"]:
        r = capability_check()
        out = Path(__file__).resolve().parents[3] / "docs" / "eval" / "phase6" / "generator_capability_vqmivc.json"
        out.write_text(json.dumps(r, indent=1))
        print(json.dumps(r, indent=1))
