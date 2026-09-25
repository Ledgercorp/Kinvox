"""Generator zoo: one call signature for every attack generator Kinvox-CM is trained or tested on.

    g = load("zipvoice")
    wav16k, meta = g.synthesize(text, reference=wav16k_of_target, reference_text="...")

`meta` records the generator, its lineage, the settings and the wall-clock generation time, so
real-time attack latency can be reported per family.

sherpa-onnx drives Piper, Kokoro, Kitten, Matcha, Supertonic, ZipVoice and Pocket TTS.
kNN-VC is re-implemented here from the paper's algorithm (WavLM layer-6 features, k=4 cosine
nearest neighbours from the target's matching set, prematched HiFi-GAN vocoder from the
bshall/knn-vc release) because its upstream matcher imports torchaudio, which is not installed.
Soft-VC uses the bshall hubert / acoustic-model / hifigan modules from their pinned clones.
Coqui generators (YourTTS, VCTK-VITS, FreeVC) live in the separate TTS environment
(scripts/build_clone_corpus.py) and are not loaded here.
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..audio import SR
from ..registry import GENERATORS, MODELS

OSS = Path("/home/user/oss")
THREADS = int(__import__("os").environ.get("KINVOX_GEN_THREADS", "4"))


def _resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    from math import gcd

    from scipy.signal import resample_poly

    if a == b:
        return np.asarray(x, dtype=np.float32)
    g = gcd(a, b)
    return resample_poly(x, b // g, a // g).astype(np.float32)


@dataclass
class Output:
    wav: np.ndarray  # 16 kHz float32
    meta: dict


class _Sherpa:
    def __init__(self, name: str, model_config, sid_count: int = 1):
        import sherpa_onnx

        self.name = name
        cfg = sherpa_onnx.OfflineTtsConfig(model=model_config)
        if not cfg.validate():
            raise ValueError(f"{name}: invalid sherpa-onnx config")
        self.tts = sherpa_onnx.OfflineTts(cfg)
        self.sid_count = sid_count

    def synthesize(self, text: str, reference: np.ndarray | None = None, reference_text: str | None = None,
                   sid: int = 0, speed: float = 1.0, num_steps: int | None = None, extra: dict | None = None) -> Output:
        import sherpa_onnx

        gc = sherpa_onnx.GenerationConfig()
        gc.sid = int(sid)
        gc.speed = float(speed)
        if num_steps is not None:
            gc.num_steps = int(num_steps)
        if reference is not None:
            gc.reference_audio = np.asarray(reference, dtype=np.float32)
            gc.reference_sample_rate = SR
        if reference_text is not None:
            gc.reference_text = reference_text
        for k, v in (extra or {}).items():
            gc.extra[k] = str(v)
        t0 = time.perf_counter()
        a = self.tts.generate(text, gc)
        dt = time.perf_counter() - t0
        wav = _resample(np.asarray(a.samples, dtype=np.float32), a.sample_rate, SR)
        return Output(wav, {"generator": self.name, "sid": sid, "speed": speed, "num_steps": num_steps,
                            "native_sr": a.sample_rate, "gen_seconds": round(dt, 3), "audio_seconds": round(len(wav) / SR, 3)})


def _model_config(**kw):
    import sherpa_onnx

    return sherpa_onnx.OfflineTtsModelConfig(num_threads=THREADS, provider="cpu", debug=False, **kw)


def load_sherpa(name: str, voice: str | None = None) -> _Sherpa:
    import sherpa_onnx as so

    m = MODELS
    if name == "piper":
        d = m / f"vits-piper-{voice or 'en_US-lessac-medium'}"
        onnx = next(d.glob("*.onnx"))
        return _Sherpa(f"piper:{d.name[11:]}", _model_config(vits=so.OfflineTtsVitsModelConfig(
            model=str(onnx), tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"))))
    if name == "kokoro":
        d = m / "kokoro-en-v0_19"
        return _Sherpa("kokoro", _model_config(kokoro=so.OfflineTtsKokoroModelConfig(
            model=str(d / "model.onnx"), voices=str(d / "voices.bin"), tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"))), sid_count=11)
    if name == "kitten":
        d = m / "kitten-nano-en-v0_1-fp16"
        return _Sherpa("kitten", _model_config(kitten=so.OfflineTtsKittenModelConfig(
            model=str(d / "model.fp16.onnx"), voices=str(d / "voices.bin"), tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"))), sid_count=8)
    if name == "matcha":
        d = m / "matcha-icefall-en_US-ljspeech"
        return _Sherpa("matcha", _model_config(matcha=so.OfflineTtsMatchaModelConfig(
            acoustic_model=str(d / "model-steps-3.onnx"), vocoder=str(m / "vocos-22khz-univ.onnx"), tokens=str(d / "tokens.txt"),
            data_dir=str(d / "espeak-ng-data"))))
    if name == "supertonic":
        d = m / "sherpa-onnx-supertonic-3-tts-int8-2026-05-11"
        return _Sherpa("supertonic", _model_config(supertonic=so.OfflineTtsSupertonicModelConfig(
            duration_predictor=str(d / "duration_predictor.int8.onnx"), text_encoder=str(d / "text_encoder.int8.onnx"),
            vector_estimator=str(d / "vector_estimator.int8.onnx"), vocoder=str(d / "vocoder.int8.onnx"), tts_json=str(d / "tts.json"),
            unicode_indexer=str(d / "unicode_indexer.bin"), voice_style=str(d / "voice.bin"))), sid_count=10)
    if name == "zipvoice":
        d = m / "sherpa-onnx-zipvoice-distill-zh-en-emilia"
        return _Sherpa("zipvoice", _model_config(zipvoice=so.OfflineTtsZipvoiceModelConfig(
            text_model=str(d / "text_encoder.onnx"), flow_matching_model=str(d / "fm_decoder.onnx"), vocoder=str(d / "vocos_24khz.onnx"),
            tokens=str(d / "tokens.txt"), data_dir=str(d / "espeak-ng-data"), lexicon=str(d / "pinyin.raw"))))
    if name == "pocket":
        d = m / "sherpa-onnx-pocket-tts-int8-2026-01-26"
        return _Sherpa("pocket", _model_config(pocket=so.OfflineTtsPocketModelConfig(
            lm_flow=str(d / "lm_flow.int8.onnx"), lm_main=str(d / "lm_main.int8.onnx"), encoder=str(d / "encoder.onnx"),
            decoder=str(d / "decoder.int8.onnx"), text_conditioner=str(d / "text_conditioner.onnx"), vocab_json=str(d / "vocab.json"),
            token_scores_json=str(d / "token_scores.json"))))
    raise KeyError(name)


# --------------------------------------------------------------------------- kNN-VC


class KnnVC:
    """kNN-VC (Baas, van Niekerk, Kamper 2023). Converts `source` speech into the target voice using
    only a matching set of the target's own speech: no training, no transcript."""

    name = "knnvc"

    def __init__(self, k: int = 4):
        import json

        import torch

        from ..features.ssl import load_wavlm

        sys.path.insert(0, str(OSS / "knn-vc"))
        from hifigan.models import Generator as HiFiGAN  # noqa: E402  (bshall/knn-vc @ c616845, MIT)
        from hifigan.utils import AttrDict  # noqa: E402

        torch.set_num_threads(THREADS)
        self.torch = torch
        self.k = k
        self.wavlm = load_wavlm()
        cfg = AttrDict(json.loads((OSS / "knn-vc" / "hifigan" / "config_v1_wavlm.json").read_text()))
        self.hifigan = HiFiGAN(cfg)
        sd = torch.load(MODELS / "prematch_g_02500000.pt", map_location="cpu", weights_only=False)
        self.hifigan.load_state_dict(sd["generator"])
        self.hifigan.eval()
        self.hifigan.remove_weight_norm()

    def _feats(self, wav: np.ndarray):
        t = self.torch
        with t.inference_mode():
            x = t.from_numpy(np.asarray(wav, dtype=np.float32))[None]
            f = self.wavlm.extract_features(x, output_layer=6, ret_layer_results=False)[0]
        return f.squeeze(0)  # (T, 1024)

    def match_features(self, matching_set: list[np.ndarray]):
        return self.torch.cat([self._feats(w) for w in matching_set], 0)

    def synthesize(self, source: np.ndarray, matching_set: list[np.ndarray] | None = None, match_feats=None) -> Output:
        """Latency note: gen_seconds covers the query features, matching and vocoding; the
        matching-set features are a one-off cost per target (an attacker computes them once)."""
        t = self.torch
        m = match_feats if match_feats is not None else self.match_features(matching_set)
        t0 = time.perf_counter()
        q = self._feats(source)
        with t.inference_mode():
            sim = t.nn.functional.normalize(q, dim=-1) @ t.nn.functional.normalize(m, dim=-1).T
            idx = sim.topk(k=min(self.k, m.shape[0]), dim=-1).indices
            out = m[idx].mean(1)
            wav = self.hifigan(out[None]).squeeze().cpu().numpy()
        dt = time.perf_counter() - t0
        return Output(wav.astype(np.float32), {"generator": "knnvc", "k": self.k, "matching_frames": int(m.shape[0]),
                                               "gen_seconds": round(dt, 3), "audio_seconds": round(len(wav) / SR, 3)})


# --------------------------------------------------------------------------- Soft-VC


class SoftVC:
    """Soft-VC (van Niekerk et al. 2022): HuBERT-soft units -> acoustic model -> HiFi-GAN, into the
    LJSpeech voice. Any-to-one, so its output is synthetic speech but not a clone of our targets."""

    name = "softvc"

    def __init__(self):
        import torch

        # bshall/knn-vc and bshall/hifigan both ship a top-level package named "hifigan".
        for mod in [m for m in sys.modules if m == "hifigan" or m.startswith("hifigan.")]:
            del sys.modules[mod]
        sys.path[:] = [p for p in sys.path if not p.endswith("knn-vc")]
        for p in ("hubert", "acoustic-model", "hifigan"):
            sys.path.insert(0, str(OSS / p))
        from acoustic.model import AcousticModel  # noqa: E402  (bshall/acoustic-model @ 8036861, MIT)
        from hifigan.generator import HifiganGenerator  # noqa: E402  (bshall/hifigan @ 49c16c9, MIT)
        from hubert.model import HubertSoft  # noqa: E402  (bshall/hubert @ c01819f, MIT)
        from torch.nn.modules.utils import consume_prefix_in_state_dict_if_present

        torch.set_num_threads(THREADS)
        self.torch = torch

        def ld(model, path):
            sd = torch.load(path, map_location="cpu", weights_only=False)
            sd = sd.get("hubert", sd.get("acoustic-model", sd.get("generator", sd)))
            consume_prefix_in_state_dict_if_present(sd, "module.")
            model.load_state_dict(sd)
            return model.eval()

        self.hubert = ld(HubertSoft(), MODELS / "hubert-soft-35d9f29f.pt")
        self.acoustic = ld(AcousticModel(discrete=False, upsample=True), MODELS / "hubert-soft-0321fd7e.pt")
        self.vocoder = ld(HifiganGenerator(), MODELS / "hifigan-hubert-soft-65f03469.pt")

    def synthesize(self, source: np.ndarray) -> Output:
        t = self.torch
        t0 = time.perf_counter()
        with t.inference_mode():
            x = t.from_numpy(np.asarray(source, dtype=np.float32))[None, None]
            units = self.hubert.units(x)
            mel = self.acoustic.generate(units).transpose(1, 2)
            wav = self.vocoder(mel).squeeze().cpu().numpy()
        dt = time.perf_counter() - t0
        return Output(wav.astype(np.float32), {"generator": "softvc", "gen_seconds": round(dt, 3), "audio_seconds": round(len(wav) / SR, 3)})


def lineage(name: str) -> dict:
    g = GENERATORS[name.split(":")[0]]
    return {"generator": g.name, "architecture_family": g.architecture_family, "vocoder_family": g.vocoder_family,
            "encoder_family": g.encoder_family, "split": g.split, "license": g.license}
