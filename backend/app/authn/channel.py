"""Channel simulation shared by enrollment and the evaluation harness.

`telephone()` approximates a narrowband phone call: 8 kHz sampling,
300-3400 Hz passband and G.711 mu-law companding. Enrollment uses it to
derive a narrowband voiceprint so phone-quality clips can be compared
against a channel-matched reference.
"""

import io

import numpy as np
import soundfile as sf

SR = 16000


def resample(wav: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    if orig_sr == target_sr:
        return wav.astype(np.float32)
    import librosa

    return librosa.resample(wav.astype(np.float32), orig_sr=orig_sr, target_sr=target_sr)


def _mu_law(x: np.ndarray, mu: float = 255.0) -> np.ndarray:
    x = np.clip(x, -1, 1)
    enc = np.sign(x) * np.log1p(mu * np.abs(x)) / np.log1p(mu)
    q = np.round((enc + 1) / 2 * mu) / mu * 2 - 1  # 8-bit quantisation
    return np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu


def telephone(wav16k: np.ndarray) -> np.ndarray:
    """16 kHz in, 16 kHz out, with only telephone-band content left."""
    narrow = resample(wav16k, SR, 8000)
    spec = np.fft.rfft(narrow)
    freqs = np.fft.rfftfreq(len(narrow), 1 / 8000)
    spec[(freqs < 300) | (freqs > 3400)] = 0
    narrow = np.fft.irfft(spec, n=len(narrow))
    peak = np.max(np.abs(narrow)) or 1.0
    narrow = _mu_law(narrow / peak * 0.9) * peak / 0.9
    return resample(narrow.astype(np.float32), 8000, SR)


def codec_roundtrip(wav16k: np.ndarray, fmt: str, subtype: str, compression_level: float) -> np.ndarray:
    """Encode and decode through a lossy codec via libsndfile (e.g. OGG/OPUS, MP3)."""
    buf = io.BytesIO()
    sf.write(buf, wav16k, SR, format=fmt, subtype=subtype, compression_level=compression_level)
    buf.seek(0)
    out, sr = sf.read(buf, dtype="float32", always_2d=True)
    return resample(out.mean(axis=1), sr, SR)


def add_noise(wav16k: np.ndarray, snr_db: float, seed: int = 0) -> np.ndarray:
    """Add pink-ish (1/f) noise at the given SNR relative to the speech power."""
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(len(wav16k))
    spec = np.fft.rfft(white)
    f = np.fft.rfftfreq(len(white), 1 / SR)
    spec[1:] /= np.sqrt(f[1:])
    spec[0] = 0
    noise = np.fft.irfft(spec, n=len(white))
    sig_power = np.mean(wav16k**2) or 1e-12
    noise *= np.sqrt(sig_power / (np.mean(noise**2) * 10 ** (snr_db / 10)))
    return (wav16k + noise).astype(np.float32)
