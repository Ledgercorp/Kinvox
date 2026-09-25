"""Kinvox-CM registries: every real-speech source, every generator, every model artifact.

Nothing here downloads. Paths are resolved from environment variables so the same code runs on
another machine:

    KINVOX_P5_MODELS   directory with the Phase 5 artifacts (default /home/user/p5models)
    KINVOX_P5_DATA     directory with generated Phase 5 audio (default backend/p5_data)
    KINVOX_EVAL_DATA   Phase 3/4 evaluation tree (default backend/eval_data)

Generator lineage is recorded on three axes because detectors mostly learn *vocoder* and
*acoustic-model* artifacts, and two systems that share either are not independent evidence:
    architecture_family  the acoustic model / conversion approach
    vocoder_family       the waveform generator
    encoder_family       any SSL content encoder the generator relies on
The generator split (TRAIN / CALIB / FINAL) is assigned per architecture family, and the FINAL
families share neither an architecture nor a vocoder family with TRAIN or CALIB.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
MODELS = Path(os.environ.get("KINVOX_P5_MODELS", "/home/user/p5models"))
P5_DATA = Path(os.environ.get("KINVOX_P5_DATA", str(BACKEND / "p5_data")))
EVAL_DATA = Path(os.environ.get("KINVOX_EVAL_DATA", str(BACKEND / "eval_data")))
EVAL_DATA_P4 = Path(os.environ.get("KINVOX_EVAL_DATA_P4", str(BACKEND / "eval_data_p4")))
MSSNSD = Path(os.environ.get("KINVOX_MSSNSD", "/home/user/oss/MS-SNSD"))

TRAIN, CALIB, FINAL = "train", "calib", "final"
SPLITS = (TRAIN, CALIB, FINAL)


# --------------------------------------------------------------------------- real speech


@dataclass(frozen=True)
class RealSource:
    name: str
    version: str
    source: str
    license: str
    language: str
    sample_rate: int
    speakers: int | None
    permitted_use: str  # train+ship | eval-only | excluded
    notes: str = ""


REAL_SOURCES = {
    "librispeech": RealSource(
        "librispeech", "test-other + train-clean-100 subsets", "copy inside github.com/resemble-ai/Resemblyzer audio_data/ (commit in docs/DATASETS.md)",
        "CC BY 4.0", "en", 16000, 261, "train+ship",
        "10 test-other speakers x 10 utterances, 251 train-clean-100 speakers x 1 utterance; read audiobook speech"),
    "vctk56": RealSource(
        "vctk56", "MS-SNSD clean_train (Valentini 56-speaker VCTK subset)", "github.com/microsoft/MS-SNSD @ master, clean_train/pXXX_NNN.wav (first 40 per speaker fetched)",
        "CC BY 4.0 (VCTK, per the MS-SNSD licence section)", "en", 16000, 58, "train+ship",
        "never used in any earlier Kinvox phase; 30 speakers are reserved for the Phase 5 final set"),
    "mssnsd-noise": RealSource(
        "mssnsd-noise", "MS-SNSD noise_train", "github.com/microsoft/MS-SNSD @ master, noise_train/*.wav",
        "Freesound files CC0; DEMAND files CC BY-SA 3.0 (MS-SNSD licence section; per-file source not stated)", "-", 16000, None, "train+ship",
        "used only as additive noise for augmentation"),
    "dt": RealSource("dt", "Resemblyzer audio_data/donald_trump", "Resemblyzer repo", "not stated", "en", 16000, 1, "excluded",
                     "licence not stated: not used for Kinvox-CM training or evaluation"),
}


# --------------------------------------------------------------------------- generators


@dataclass(frozen=True)
class Generator:
    name: str
    architecture_family: str
    vocoder_family: str
    encoder_family: str | None
    split: str  # train | calib | final
    cloning: bool  # can target an arbitrary enrolled speaker from a reference clip
    license: str
    provenance: str
    artifacts: tuple[str, ...] = field(default_factory=tuple)  # file names under MODELS (hash in ARTIFACT_SHA256)
    notes: str = ""


GENERATORS = {
    # ---- TRAIN families -------------------------------------------------------------------
    "yourtts": Generator("yourtts", "vits", "hifigan", None, TRAIN, True, "CC BY-NC-ND 4.0 (evaluation/training data only; outputs never shipped)",
                         "Coqui release v0.10.1_models, zip sha256 7cd88d2d..."),
    "vctk_vits": Generator("vctk_vits", "vits", "hifigan", None, TRAIN, False, "Apache-2.0 (model); VCTK CC BY 4.0", "Coqui release v0.6.1_models, zip sha256 ad753e52..."),
    "lj_vits": Generator("lj_vits", "vits", "hifigan", None, TRAIN, False, "Apache-2.0", "Coqui release v0.6.1_models, zip sha256 061ed890..."),
    "piper": Generator("piper", "vits", "hifigan", None, TRAIN, False, "MIT (piper code); voices: see each MODEL_CARD (lessac: Blizzard 2013 licence)",
                       "k2-fsa/sherpa-onnx release tts-models vits-piper-{en_US-lessac-medium,en_US-amy-low,en_GB-alan-medium,en_US-ryan-high,en_GB-jenny_dioco-medium}",
                       notes="five single-speaker Piper voices; VITS architecture, so the same family as YourTTS / VCTK-VITS"),
    "freevc": Generator("freevc", "vc-ssl-bottleneck", "hifigan", "wavlm", TRAIN, True, "MIT", "Coqui release v0.13.0_models, zip sha256 fe0a735f..."),
    "softvc": Generator("softvc", "vc-hubert-soft", "hifigan", "hubert", TRAIN, False, "MIT (bshall/soft-vc, hubert, acoustic-model, hifigan)",
                        "GitHub releases bshall/hubert v0.2, bshall/acoustic-model v0.1, bshall/hifigan v0.1",
                        ("hubert-soft-35d9f29f.pt", "hubert-soft-0321fd7e.pt", "hifigan-hubert-soft-65f03469.pt"),
                        "any-to-one conversion into the LJSpeech voice: synthetic, not a target clone"),
    "tortoise": Generator("tortoise", "ar-transformer-diffusion", "univnet", None, TRAIN, True, "Apache-2.0",
                          "github.com/neonbjb/tortoise-tts release checkpoints; SHA256SUMS in docs/eval/tortoise_v2_SHA256SUMS.txt"),
    # ---- CALIB families -------------------------------------------------------------------
    "knnvc": Generator("knnvc", "vc-knn-retrieval", "hifigan", "wavlm", CALIB, True, "MIT (bshall/knn-vc); WavLM MIT (Microsoft)",
                       "GitHub release bshall/knn-vc v0.1", ("WavLM-Large.pt", "prematch_g_02500000.pt"),
                       "shares the WavLM content encoder with FreeVC; different conversion mechanism and vocoder weights"),
    "kokoro": Generator("kokoro", "styletts2", "istftnet", None, CALIB, False, "Apache-2.0", "k2-fsa/sherpa-onnx release tts-models kokoro-en-v0_19",
                        ("kokoro-en-v0_19/model.onnx",)),
    "kitten": Generator("kitten", "kitten-tts", "unknown", None, CALIB, False, "Apache-2.0", "k2-fsa/sherpa-onnx release tts-models kitten-nano-en-v0_1-fp16",
                        ("kitten-nano-en-v0_1-fp16/model.fp16.onnx",), "architecture not documented in the release; kept as its own family"),
    # ---- FINAL families (flow matching + Vocos: no architecture or vocoder shared with train/calib)
    "zipvoice": Generator("zipvoice", "flow-matching", "vocos", None, FINAL, True, "Apache-2.0 (k2-fsa/ZipVoice)",
                          "k2-fsa/sherpa-onnx release tts-models sherpa-onnx-zipvoice-distill-zh-en-emilia",
                          ("sherpa-onnx-zipvoice-distill-zh-en-emilia/fm_decoder.onnx", "sherpa-onnx-zipvoice-distill-zh-en-emilia/vocos_24khz.onnx")),
    "matcha": Generator("matcha", "flow-matching", "vocos", None, FINAL, False, "Apache-2.0 (icefall); LJSpeech public domain",
                        "k2-fsa/sherpa-onnx release tts-models matcha-icefall-en_US-ljspeech + vocoder-models vocos-22khz-univ",
                        ("matcha-icefall-en_US-ljspeech/model-steps-3.onnx", "vocos-22khz-univ.onnx")),
    "pocket": Generator("pocket", "ar-continuous-latent-lm", "neural-codec-decoder", None, FINAL, True,
                        "NON-COMMERCIAL (ONNX export licence, per the release README); evaluation-only attack generator, never training data",
                        "k2-fsa/sherpa-onnx release tts-models sherpa-onnx-pocket-tts-int8-2026-01-26 (Kyutai Pocket TTS, ONNX export by KevinAHM)",
                        notes="zero-shot voice cloning from a reference clip, no transcript needed"),
    "supertonic": Generator("supertonic", "flow-matching", "supertonic-vocoder", None, FINAL, False, "MIT (Supertone, per the release LICENSE)",
                            "k2-fsa/sherpa-onnx release tts-models sherpa-onnx-supertonic-3-tts-int8-2026-05-11", notes="10 fixed voices"),
    # ---- excluded -------------------------------------------------------------------------
    "espeak": Generator("espeak", "formant", "formant", None, "excluded", False, "GPL-3.0", "apt espeak-ng", notes="toy; excluded from Kinvox-CM"),
    "manual": Generator("manual", "unknown", "unknown", None, "excluded", True, "not stated", "YouTube clips in Resemblyzer repo", notes="licence not stated"),
}


def families(split: str) -> set[str]:
    return {g.architecture_family for g in GENERATORS.values() if g.split == split}


def vocoders(split: str) -> set[str]:
    return {g.vocoder_family for g in GENERATORS.values() if g.split == split}


def check_generator_holdout() -> None:
    """FINAL families must share no architecture or vocoder family with TRAIN or CALIB, and
    CALIB must share no architecture family with TRAIN. Raises on violation."""
    seen_arch = families(TRAIN) | families(CALIB)
    seen_voc = vocoders(TRAIN) | vocoders(CALIB)
    if families(FINAL) & seen_arch:
        raise ValueError(f"final architecture families also used in train/calib: {families(FINAL) & seen_arch}")
    if vocoders(FINAL) & seen_voc:
        raise ValueError(f"final vocoder families also used in train/calib: {vocoders(FINAL) & seen_voc}")
    if families(CALIB) & families(TRAIN):
        raise ValueError(f"calibration architecture families also used in training: {families(CALIB) & families(TRAIN)}")


# --------------------------------------------------------------------------- artifacts (hash-pinned)

def _load_artifacts() -> dict:
    import json

    return json.loads((Path(__file__).with_name("artifacts.json")).read_text())


# name -> {sha256, size_bytes, url}; generated from the download log, never typed by hand.
ARTIFACTS = _load_artifacts()


def artifact_path(name: str) -> Path:
    if name not in ARTIFACTS:
        raise KeyError(f"unknown artifact {name!r}")
    return MODELS / name


def verify_artifact(name: str) -> Path:
    """Return the path if the file exists and matches its pinned SHA-256; raise otherwise."""
    p = artifact_path(name)
    if not p.exists():
        raise FileNotFoundError(f"artifact {name} missing at {p}")
    got = sha256_file(p)
    if got != ARTIFACTS[name]["sha256"]:
        raise ValueError(f"artifact {name} hash mismatch: {got} != {ARTIFACTS[name]['sha256']}")
    return p


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()
