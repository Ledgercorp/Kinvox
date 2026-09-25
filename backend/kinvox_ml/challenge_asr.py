"""Local transcription (sherpa-onnx Whisper base.en, hash-pinned in the app registry). Used to
give ZipVoice the transcript of the attacker's reference clip, and to score whether a clone
said the challenge phrase."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_rec = None


def recognizer():
    global _rec
    if _rec is None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from app.authn.challenge import WhisperRecognizer

        _rec = WhisperRecognizer("whisper-base.en", threads=2)
    return _rec


def transcribe(wav16k: np.ndarray) -> str:
    return (recognizer().transcribe(np.asarray(wav16k, dtype=np.float32)).text or "").strip()
