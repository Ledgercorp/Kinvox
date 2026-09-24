"""Audio quality and channel analysis.

Everything here is signal measurement, not machine learning. The thresholds
that turn these measurements into "good/degraded/poor" and
"wideband/narrowband" live in the calibration file, next to the provenance of
how they were chosen.
"""

from dataclasses import asdict, dataclass, field

import numpy as np

from .channel import SR

FRAME = 480  # 30 ms at 16 kHz


@dataclass
class AudioQuality:
    duration_s: float
    voiced_s: float  # webrtcvad voiced frames
    snr_db: float | None  # rough estimate: voiced vs unvoiced frame energy
    clipping_ratio: float
    hf_energy_ratio: float | None  # share of 0.3-8 kHz speech energy above 3.8 kHz
    channel: str = "unknown"  # "wideband" | "narrowband" | "unknown"
    level: str = "good"  # "good" | "degraded" | "poor"
    issues: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        for k in ("duration_s", "voiced_s", "snr_db", "clipping_ratio", "hf_energy_ratio"):
            if d[k] is not None:
                d[k] = round(float(d[k]), 4)
        return d


def _vad_mask(wav16k: np.ndarray) -> np.ndarray:
    import webrtcvad

    vad = webrtcvad.Vad(2)
    n = len(wav16k) // FRAME
    pcm = (np.clip(wav16k[: n * FRAME], -1, 1) * 32767).astype(np.int16)
    return np.array([vad.is_speech(pcm[i * FRAME : (i + 1) * FRAME].tobytes(), SR) for i in range(n)], dtype=bool)


def measure(wav16k: np.ndarray, raw_peak_input: np.ndarray | None = None) -> AudioQuality:
    """Measure a 16 kHz mono clip. `raw_peak_input` is the pre-resampling signal for clipping."""
    duration = len(wav16k) / SR
    clip_src = raw_peak_input if raw_peak_input is not None else wav16k
    clipping = float(np.mean(np.abs(clip_src) >= 0.99)) if len(clip_src) else 0.0

    if len(wav16k) < FRAME * 10:
        return AudioQuality(duration, 0.0, None, clipping, None)

    mask = _vad_mask(wav16k)
    frames = wav16k[: len(mask) * FRAME].reshape(len(mask), FRAME)
    energy = np.mean(frames**2, axis=1) + 1e-12
    voiced_s = float(mask.sum() * FRAME / SR)

    snr = None
    if mask.sum() >= 5:
        speech = np.mean(energy[mask])
        # Noise floor: unvoiced frames if there are enough, else the quietest decile.
        noise = np.mean(energy[~mask]) if (~mask).sum() >= 10 else np.percentile(energy, 10)
        snr = float(10 * np.log10(max(speech - noise, 1e-12) / noise))

    hf = None
    if mask.sum() >= 5:
        spec = np.abs(np.fft.rfft(frames[mask] * np.hanning(FRAME), axis=1)) ** 2
        freqs = np.fft.rfftfreq(FRAME, 1 / SR)
        band = spec[:, freqs >= 300].sum()
        hf = float(spec[:, freqs >= 3800].sum() / band) if band > 0 else None

    return AudioQuality(duration, voiced_s, snr, clipping, hf)


def classify(q: AudioQuality, thresholds: dict, min_speech_s: float, speech_s: float) -> AudioQuality:
    """Apply calibration thresholds. Mutates and returns `q`."""
    if q.hf_energy_ratio is None:
        q.channel = "unknown"
    elif q.hf_energy_ratio <= thresholds["narrowband_hf_ratio_max"]:
        q.channel = "narrowband"
    else:
        q.channel = "wideband"

    issues: list[str] = []
    poor = False
    if speech_s < min_speech_s:
        issues.append("insufficient_speech")
        poor = True
    if q.clipping_ratio > thresholds["clipping_ratio_poor"]:
        issues.append("heavy_clipping")
        poor = True
    elif q.clipping_ratio > thresholds["clipping_ratio_degraded"]:
        issues.append("clipping")
    if q.snr_db is None:
        issues.append("snr_unmeasurable")
    elif q.snr_db < thresholds["snr_db_poor"]:
        issues.append("very_noisy")
        poor = True
    elif q.snr_db < thresholds["snr_db_degraded"]:
        issues.append("noisy")
    if q.channel == "unknown":
        issues.append("channel_unknown")

    q.issues = issues
    q.level = "poor" if poor else ("degraded" if issues else "good")
    return q
