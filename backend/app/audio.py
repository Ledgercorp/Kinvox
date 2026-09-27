import io

import numpy as np
import soundfile as sf


class AudioError(ValueError):
    pass


def decode_audio(data: bytes) -> tuple[np.ndarray, int]:
    """Decode an uploaded clip to mono float32.

    The web client always sends 16 kHz mono WAV (it converts recordings and
    uploaded files in the browser), so libsndfile formats are enough here and
    the server needs no ffmpeg.
    """
    if not data:
        raise AudioError("Empty audio upload.")
    try:
        wav, sr = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as exc:  # libsndfile raises a variety of errors
        raise AudioError(
            "Unsupported or corrupt audio. Send WAV, FLAC or OGG (the web app converts automatically)."
        ) from exc
    wav = wav.mean(axis=1)
    if wav.size == 0:
        raise AudioError("Audio contains no samples.")
    return wav, sr
