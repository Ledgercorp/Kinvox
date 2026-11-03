"""IMS-Toucan v3.0 (Apache-2.0, DigitalPhonetics/IMS-Toucan tag v3.0 = 53742f8) for the Phase 6 FINAL set.

Offline adaptation of InferenceInterfaces/ToucanTTSInterface + ControllableInterface:
  * no SpeechBrain ECAPA (Hugging Face only, unreachable): voices come from the release's
    embedding GAN (`embedding_gan.pt`), seeded deterministically, never from reference audio;
  * no AudioSeal watermark (weights on dl.fbaipublicfiles, unreachable; an attacker would not
    apply it either, and Kinvox does not use watermark detection).
Weights: GitHub release v3.0 assets ToucanTTS_Meta.pt, Vocoder.pt, embedding_gan.pt (hashes below).
Loading is allowed at any time; SYNTHESIS is refused until the Phase 6 freeze exists (freeze6).
"""

from __future__ import annotations

import hashlib
import os
import sys
import types
from pathlib import Path

import numpy as np

REPO = Path("/home/user/oss/IMS-Toucan-v3.0")
WEIGHTS = Path("/home/user/tts_models/toucan_v3.0")
SHA256 = {"ToucanTTS_Meta.pt": "a875446cd80a7b27f8a7a65b5fd1df6bd2f11c89409ab2e4342d6b7e6dff1755",
          "Vocoder.pt": "1e3e4b03bd4ec1665706bcb78c21f47386439774cc53010e1f7c8d3b82d6006d",
          "embedding_gan.pt": "d8e9cdad432cc4ee0301754cce730d000c37b26a4cf3baab21a5c3447b725fc9"}


def _sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


class Toucan:
    def __init__(self, verify: bool = True):
        import torch

        for f, h in SHA256.items():
            if verify and _sha(WEIGHTS / f) != h:
                raise RuntimeError(f"{f}: hash mismatch")
        sys.modules.setdefault("sounddevice", types.ModuleType("sounddevice"))  # playback only, unused
        if "transphone" not in sys.modules:  # zero-shot g2p for languages espeak lacks; English uses espeak
            tp, g2p = types.ModuleType("transphone"), types.ModuleType("transphone.g2p")
            g2p.read_g2p = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("transphone unavailable offline"))
            tp.g2p = g2p
            sys.modules.update({"transphone": tp, "transphone.g2p": g2p})
        sys.path.insert(0, str(REPO))
        cwd = os.getcwd()
        os.chdir(REPO)
        try:
            from Architectures.ControllabilityGAN.GAN import GanWrapper
            from Architectures.ToucanTTS.InferenceToucanTTS import ToucanTTS
            from Architectures.Vocoder.HiFiGAN_Generator import HiFiGAN
            from Preprocessing.TextFrontend import ArticulatoryCombinedTextFrontend, get_language_id

            torch.manual_seed(6600)  # GanWrapper samples its 1,100 latent voices at construction
            ck = torch.load(WEIGHTS / "ToucanTTS_Meta.pt", map_location="cpu")
            self.phone2mel = ToucanTTS(weights=ck["model"], config=ck["config"])
            with torch.no_grad():
                self.phone2mel.store_inverse_all()
            self.phone2mel.eval()
            self.vocoder = HiFiGAN()
            self.vocoder.load_state_dict(torch.load(WEIGHTS / "Vocoder.pt", map_location="cpu"))
            self.vocoder.eval()
            self.vocoder.remove_weight_norm()
            self.text2phone = ArticulatoryCombinedTextFrontend(language="eng", add_silence_to_end=True)
            self.lang_id = get_language_id("eng")
            self.gan = GanWrapper(str(WEIGHTS / "embedding_gan.pt"), device="cpu")
        finally:
            os.chdir(cwd)
        self.torch = torch
        self.sr = 24000

    def voice(self, seed: int):
        self.gan.set_latent(seed % 1100)
        return self.gan.modify_embed(self.torch.zeros(6)).squeeze()

    def synthesize(self, text: str, voice_seed: int, temperature: float = 0.2) -> np.ndarray:
        from .freeze6 import require_frozen

        require_frozen()
        emb = self.voice(voice_seed)
        with self.torch.inference_mode():
            phones = self.text2phone.string_to_tensor(text)
            mel = self.phone2mel(phones, utterance_embedding=emb, lang_id=self.lang_id, return_duration_pitch_energy=False,
                                 glow_sampling_temperature=temperature)
            if isinstance(mel, tuple):
                mel = mel[0]
            wav, _, _ = self.vocoder(mel.unsqueeze(0))
        return wav.squeeze().cpu().numpy().astype(np.float32)


if __name__ == "__main__":
    t = Toucan()
    print("loaded", sum(p.numel() for p in t.phone2mel.parameters()) / 1e6, "M acoustic params; voice dim", tuple(t.voice(0).shape))
