"""Process-wide AuthenticationEngine, built lazily from settings."""

import logging
import threading

from ..config import get_settings
from ..voice import get_embedder
from .antispoof import load_detector
from .calibration import Calibration
from .engine import AuthenticationEngine

log = logging.getLogger("kinvox.authn")
_engine: AuthenticationEngine | None = None
_lock = threading.Lock()


def get_engine() -> AuthenticationEngine:
    global _engine
    if _engine is None:
        with _lock:
            if _engine is None:
                s = get_settings()
                detector = load_detector(s.antispoof, s.antispoof_weights, s.torch_threads)
                if not detector.available:
                    log.warning("Anti-spoof detector unavailable (%s). Every check will return 'could not verify'.",
                                getattr(detector, "reason", ""))
                calibration = Calibration.load(s.calibration_path)
                if calibration.status != "validated":
                    log.warning("Calibration %s is %s", calibration.version, calibration.status)
                _engine = AuthenticationEngine(
                    get_embedder(), detector, calibration, s.enroll_min_speech_s, s.verify_min_speech_s
                )
    return _engine


def set_engine(engine: AuthenticationEngine | None) -> None:
    """Tests use this to install an engine with fake models."""
    global _engine
    _engine = engine
