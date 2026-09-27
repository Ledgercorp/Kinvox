"""Process-wide AuthenticationEngine, built lazily from settings."""

import logging
import threading

from ..config import get_settings
from ..voice import get_embedder
from .antispoof import load_detectors
from .calibration import Calibration
from .engine import AuthenticationEngine
from .replay import FakeReplayDetector, NoReplayDetector

from .challenge import SpeechRecognizer, load_recognizer

log = logging.getLogger("kinvox.authn")
_engine: AuthenticationEngine | None = None
_recognizer: SpeechRecognizer | None = None
_lock = threading.Lock()


def get_recognizer() -> SpeechRecognizer:
    global _recognizer
    if _recognizer is None:
        with _lock:
            if _recognizer is None:
                s = get_settings()
                _recognizer = load_recognizer(s.asr, s.asr_threads)
                if not _recognizer.available:
                    log.warning("ASR unavailable (%s): challenge-response cannot pass.", getattr(_recognizer, "reason", ""))
    return _recognizer


def set_recognizer(r: SpeechRecognizer | None) -> None:
    global _recognizer
    _recognizer = r


def get_engine() -> AuthenticationEngine:
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                s = get_settings()
                detectors = load_detectors(s.antispoof.split(","), s.torch_threads)
                for d in detectors:
                    if not d.available:
                        log.warning("Spoof detector %s unavailable (%s).", d.name, getattr(d, "reason", ""))
                calibration = Calibration.load(s.calibration_path)
                if calibration.status != "validated":
                    log.warning("Calibration %s is %s", calibration.version, calibration.status)
                replay = FakeReplayDetector() if s.replay_detector == "fake" else NoReplayDetector()
                _engine = AuthenticationEngine(
                    get_embedder(), detectors, calibration, s.enroll_min_speech_s, s.verify_min_speech_s, replay=replay
                )
    return _engine


def set_engine(engine: AuthenticationEngine | None) -> None:
    """Tests use this to install an engine with fake models."""
    global _engine
    _engine = engine
