"""Phase 6 registry: generator families, corpora and deterministic partitions.

Committed BEFORE any Phase 6 final audio exists. Changing a split here after the final set is
scored turns that final set into development data (enforced by the Phase 6 freeze record).

Splits
    train            commercial-safe families that may train the commercial candidate
    train-research   families whose output is not commercial-safe (false/unknown provenance):
                     used only in clearly labelled non-commercial research experiments
    calib            model selection, fusion, thresholds, streaming parameters (commercial-safe)
    dev-eval         development diagnostics only (never trains, never fits a threshold)
    final            held out: never generated before the Phase 6 freeze
Architecture families and vocoder families of `final` appear in no other split.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

TRAIN, TRAIN_RESEARCH, CALIB, DEV_EVAL, FINAL = "train", "train-research", "calib", "dev-eval", "final"
SPLITS = (TRAIN, TRAIN_RESEARCH, CALIB, DEV_EVAL, FINAL)


@dataclass(frozen=True)
class Gen:
    name: str
    architecture_family: str
    vocoder_family: str
    cloning: bool
    split: str
    provenance: str          # key in p6.provenance.SOURCES
    source: str
    notes: str = ""


GENERATORS6: dict[str, Gen] = {g.name: g for g in [
    # ---------------- TRAIN (commercial-safe)
    Gen("vctk_vits", "vits", "hifigan", False, TRAIN, "vctk_vits", "Coqui GitHub release"),
    Gen("lj_vits", "vits", "hifigan", False, TRAIN, "lj_vits", "Coqui GitHub release"),
    Gen("cv_vits", "vits", "hifigan", False, TRAIN, "coqui:cv-vits", "Coqui GitHub release (Common Voice VITS, several languages)"),
    Gen("tacotron2", "ar-attention-seq2seq", "hifigan", False, TRAIN, "coqui:tacotron2-DDC", "Coqui GitHub release (LJSpeech Tacotron2-DDC)"),
    Gen("glowtts", "flow-acoustic", "multiband-melgan", False, TRAIN, "coqui:glow-tts", "Coqui GitHub release (LJSpeech Glow-TTS)"),
    Gen("speedyspeech", "nonar-duration", "hifigan", False, TRAIN, "coqui:speedy-speech", "Coqui GitHub release"),
    Gen("fastpitch", "nonar-duration", "hifigan", False, TRAIN, "coqui:fast_pitch", "Coqui GitHub release (LJSpeech)"),
    Gen("matcha", "flow-matching", "vocos", False, TRAIN, "matcha", "sherpa-onnx release"),
    Gen("kokoro", "styletts2", "istftnet", False, TRAIN, "kokoro", "sherpa-onnx release"),
    Gen("freevc", "vc-ssl-bottleneck", "hifigan", True, TRAIN, "freevc", "Coqui GitHub release"),
    Gen("softvc", "vc-hubert-soft", "hifigan", False, TRAIN, "softvc", "bshall GitHub releases"),
    Gen("tortoise", "ar-transformer-diffusion", "univnet", True, TRAIN, "tortoise", "Phase 4/5 clips (Coqui GitHub release weights)"),
    # ---------------- TRAIN-RESEARCH (not commercial-safe)
    Gen("yourtts", "vits", "hifigan", True, TRAIN_RESEARCH, "yourtts", "Coqui GitHub release"),
    Gen("zipvoice", "flow-matching", "vocos", True, TRAIN_RESEARCH, "zipvoice", "sherpa-onnx release (Phase 5 FINAL family; development from Phase 6 on)"),
    Gen("piper", "vits", "hifigan", False, TRAIN_RESEARCH, "piper:en_US-lessac-medium", "sherpa-onnx release (mixed voice licences)"),
    # ---------------- CALIB (commercial-safe, unseen by training)
    Gen("knnvc", "vc-knn-retrieval", "hifigan-prematched", True, CALIB, "knnvc", "bshall/knn-vc v0.1"),
    Gen("kitten", "kitten-tts", "kitten-vocoder", False, CALIB, "kitten", "sherpa-onnx release"),
    Gen("urhythmic", "vc-unit-rhythm", "hifigan", False, CALIB, "urhythmic", "bshall/urhythmic v0.1 (any-to-one)"),
    # ---------------- DEV-EVAL (diagnostics only: licence or Phase-5-final status)
    Gen("pocket", "ar-continuous-latent-lm", "neural-codec-decoder", True, DEV_EVAL, "pocket", "sherpa-onnx release (CC BY-NC)"),
    Gen("supertonic", "flow-matching", "supertonic-vocoder", False, DEV_EVAL, "supertonic", "sherpa-onnx release (OpenRAIL-M)"),
    # ---------------- FINAL (held out; generated only after the Phase 6 freeze)
    Gen("overflow", "neural-hmm", "wavegrad", False, FINAL, "coqui:overflow", "Coqui GitHub release + WaveGrad vocoder"),
    Gen("neuralhmm", "neural-hmm", "wavegrad", False, FINAL, "coqui:neural_hmm", "Coqui GitHub release + WaveGrad vocoder"),
    Gen("toucan", "conformer-cfm", "toucan-gan-vocoder", False, FINAL, "toucan", "IMS-Toucan v3.0 GitHub release assets (tag v3.0 = 53742f8), GAN-sampled voices"),
    Gen("toucan_search", "conformer-cfm", "toucan-gan-vocoder", True, FINAL, "toucan",
        "IMS-Toucan v3.0 voices chosen by black-box search to resemble the target under a speaker model Kinvox does not use (Resemblyzer)"),
]}

# Seen-family controls allowed on FINAL speakers (they measure "new speaker / new domain" apart from "new generator")
FINAL_SEEN_CONTROLS = ("knnvc", "freevc", "zipvoice")

# ---------------------------------------------------------------- corpora
CORPORA6 = {
    # corpus: (role, domain, commercial provenance key)
    "vctk56": ("dev", "studio-read", "vctk56"),
    "librispeech": ("dev", "audiobook-read", "librispeech"),
    "speech_commands": ("dev", "own-device-browser-words", "speech_commands"),
    "audiomnist": ("dev", "office-mic-digits", "audiomnist"),
    "fsdd": ("dev", "8khz-digits", "fsdd"),
    "voices": ("replay", "loudspeaker-room-replay", "voices"),
    "crema_d": ("final", "acted-emotional", "crema_d"),
    "ears": ("final", "anechoic-spontaneous-and-read", "ears"),
}

TRAIN_SHARE = {"vctk56": 0.7, "librispeech": None, "speech_commands": 0.7, "audiomnist": 0.6, "fsdd": 1.0}


def _u(salt: str, key: str) -> float:
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def speaker_split(corpus: str, speaker: str, librispeech_p5: dict[str, str] | None = None) -> str:
    """Deterministic speaker partition for Phase 6.

    dev corpora -> train | calib ; replay corpus -> replay-dev | replay-final ; final corpora -> final.
    LibriSpeech keeps its Phase 5 train/calib assignment so no Phase 5 calibration speaker trains a
    Phase 6 model by accident."""
    role = CORPORA6[corpus][0]
    if role == "final":
        return FINAL
    if role == "replay":
        return "replay-final" if _u("kinvox-p6-voices", speaker) < 0.5 else "replay-dev"
    if corpus == "librispeech":
        return (librispeech_p5 or {}).get(f"librispeech:{speaker}", CALIB)
    return TRAIN if _u(f"kinvox-p6-{corpus}", speaker) < TRAIN_SHARE[corpus] else CALIB


def families(split: str) -> set[str]:
    return {g.architecture_family for g in GENERATORS6.values() if g.split == split}


def vocoders(split: str) -> set[str]:
    return {g.vocoder_family for g in GENERATORS6.values() if g.split == split}


def check_holdout() -> None:
    dev = set().union(*(families(s) for s in SPLITS if s != FINAL))
    dev_voc = set().union(*(vocoders(s) for s in SPLITS if s != FINAL))
    assert not families(FINAL) & dev, f"final architecture family leaked: {families(FINAL) & dev}"
    assert not vocoders(FINAL) & dev_voc, f"final vocoder family leaked: {vocoders(FINAL) & dev_voc}"
    assert not families(CALIB) & (families(TRAIN) | families(TRAIN_RESEARCH)), "calib family used in training"
    assert any(g.cloning for g in GENERATORS6.values() if g.split == FINAL), "no held-out cloning attack"
