"""Audio I/O shared by every Kinvox-CM component: 16 kHz mono float32, fixed-length windows."""

from __future__ import annotations

from pathlib import Path

import numpy as np

SR = 16000
WIN_S = 4.0
WIN = int(SR * WIN_S)


def load(path: str | Path, sr: int = SR) -> np.ndarray:
    import soundfile as sf

    try:
        wav, file_sr = sf.read(str(path), dtype="float32", always_2d=False)
    except Exception:  # mp3 and friends
        import librosa

        wav, file_sr = librosa.load(str(path), sr=None, mono=True)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if file_sr != sr:
        from scipy.signal import resample_poly
        from math import gcd

        g = gcd(int(file_sr), sr)
        wav = resample_poly(wav, sr // g, int(file_sr) // g).astype(np.float32)
    return np.ascontiguousarray(wav, dtype=np.float32)


def trim_silence(wav: np.ndarray, top_db: float = 35.0) -> np.ndarray:
    import librosa

    y, _ = librosa.effects.trim(wav, top_db=top_db)
    return y if len(y) > SR // 2 else wav


MIN_WIN = int(SR * 2.0)


def windows(wav: np.ndarray, max_windows: int = 3, win: int = WIN, min_win: int = MIN_WIN) -> list[np.ndarray]:
    """Non-overlapping windows of up to `win` samples from the start. A remainder of at least
    `min_win` is kept at its own length; shorter pieces are dropped. Nothing is tiled or
    zero-padded: looping or digital silence would be a class cue if one class needed it more
    often than the other (short VCTK utterances vs longer synthetic lines)."""
    out = []
    for start in range(0, len(wav), win):
        seg = wav[start:start + win]
        if len(seg) < min_win:
            break
        out.append(np.ascontiguousarray(seg, dtype=np.float32))
        if len(out) >= max_windows:
            break
    return out


def peak_normalise(wav: np.ndarray, peak: float = 0.9) -> np.ndarray:
    m = float(np.max(np.abs(wav))) if len(wav) else 0.0
    return (wav / m * peak).astype(np.float32) if m > 0 else wav
