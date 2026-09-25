"""Phase 6 channel simulation: real telephone codecs, real rooms, real noise.

Nothing here is physical replay. VOiCES room responses are measured impulse responses and VOiCES
distractors are real recordings of babble/music/TV in those rooms; convolving and mixing them is
still SIMULATION of a room and of noise, and is labelled so.

Commercial-safe assets only (VOiCES CC BY 4.0, generated noise, pyroomacoustics); the Phase 5
MS-SNSD noise bank (provenance unknown) is not used in Phase 6 training.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
from scipy.signal import butter, fftconvolve, sosfilt

from .. import augment as a5  # read-only reuse of Phase 5 helpers
from ..audio import SR

VOICES = Path("/home/user/p6data/voices/VOiCES_devkit/distant-16k")


def _bandpass(x, lo, hi, sr=SR):
    sos = butter(6, [lo, hi], btype="band", fs=sr, output="sos")
    return sosfilt(sos, x).astype(np.float32)


def _codec(x, args, fmt):
    return a5._fit(a5._ffmpeg(np.asarray(x, np.float32), args, fmt), len(x))


def g711u(x, r=None):
    return _codec(_bandpass(x, 300, 3400), ["-ar", "8000", "-c:a", "pcm_mulaw"], "wav")


def g711a(x, r=None):
    return _codec(_bandpass(x, 300, 3400), ["-ar", "8000", "-c:a", "pcm_alaw"], "wav")


def gsm(x, r=None):
    return _codec(_bandpass(x, 300, 3400), ["-ar", "8000", "-c:a", "libgsm"], "gsm")


def g726(x, r=None):
    return _codec(_bandpass(x, 300, 3400), ["-ar", "8000", "-c:a", "g726", "-b:a", "32k"], "wav")


def g722(x, r=None):
    return _codec(_bandpass(x, 50, 7000), ["-c:a", "g722"], "wav")


def opus_nb8(x, r=None):
    return _codec(x, ["-ar", "8000", "-c:a", "libopus", "-b:a", "8k"], "ogg")


def opus(x, r):
    return _codec(x, ["-c:a", "libopus", "-b:a", f"{int(r.choice([8, 12, 16, 24]))}k"], "ogg")


@functools.lru_cache(maxsize=1)
def _rirs() -> list[np.ndarray]:
    import soundfile as sf

    out = []
    for f in sorted(VOICES.glob("room-response/*/impulse/*.wav")):
        h, _ = sf.read(f, dtype="float32")
        h = h if h.ndim == 1 else h.mean(1)
        # the recordings contain a train of impulses: take the strongest one, 0.6 s from 5 ms before the peak
        k = int(np.argmax(np.abs(h)))
        h = h[max(0, k - 80): k + int(0.6 * SR)]
        h = h * np.hanning(2 * len(h))[len(h):] ** 0.5
        out.append((h / (np.linalg.norm(h) + 1e-9)).astype(np.float32))
    return out


@functools.lru_cache(maxsize=1)
def _noises() -> dict[str, list[np.ndarray]]:
    import soundfile as sf

    out: dict[str, list[np.ndarray]] = {"babb": [], "musi": [], "tele": []}
    for f in sorted(VOICES.glob("distractors/*/*/*.wav")):
        kind = f.parent.name
        if kind in out:
            y, _ = sf.read(f, dtype="float32")
            out[kind].append(y if y.ndim == 1 else y.mean(1))
    return out


def room_real(x, r):
    rirs = _rirs()
    if not rirs:
        return a5.room(x, r)  # simulated room if VOiCES responses are absent
    h = rirs[int(r.integers(len(rirs)))]
    y = fftconvolve(x, h)[: len(x)]
    return (y / (np.max(np.abs(y)) + 1e-9) * max(np.max(np.abs(x)), 1e-3)).astype(np.float32)


def noise_real(x, r, kind: str | None = None, snr: float | None = None):
    bank = _noises()
    kinds = [k for k, v in bank.items() if v]
    if not kinds:
        return a5._noise_at(x, float(snr or 15.0), "fallback")
    kind = kind or kinds[int(r.integers(len(kinds)))]
    src = bank[kind][int(r.integers(len(bank[kind])))]
    s = int(r.integers(0, max(1, len(src) - len(x))))
    n = np.resize(src[s: s + len(x)], len(x)).astype(np.float32)
    snr = float(r.uniform(5, 25)) if snr is None else snr
    px, pn = float(np.mean(x ** 2)) + 1e-12, float(np.mean(n ** 2)) + 1e-12
    return (x + n * np.sqrt(px / (pn * 10 ** (snr / 10)))).astype(np.float32)


def coloured_noise(x, r):
    return a5._noise_at(np.asarray(x, np.float32), float(r.uniform(8, 25)), f"coloured:{r.integers(1 << 30)}")


def cell_chain(x, r):
    y = room_real(x, r) if r.random() < 0.5 else x
    return gsm(noise_real(y, r, snr=float(r.uniform(10, 20))), r)


def speakerphone(x, r):
    y = room_real(x, r)
    y = _bandpass(y, 200, 7000)
    return g722(a5.drc(y, r), r)


# ---------------------------------------------------------------- training chains (commercial-safe)
OPS6 = {
    "room_real": room_real, "room_sim": a5.room, "noise_real": noise_real, "coloured_noise": coloured_noise,
    "g711u": g711u, "g711a": g711a, "gsm": gsm, "g726": g726, "g722": g722, "opus": opus,
    "mp3": a5.mp3, "aac": a5.aac, "resample": a5.resample, "packetloss": a5.packetloss,
    "gain": a5.gain, "clip": a5.clip, "drc": a5.drc, "mic": a5.mic, "speaker": a5.speaker,
}
_STAGE = {"room_real": 0, "room_sim": 0, "speaker": 0, "mic": 1, "noise_real": 2, "coloured_noise": 2, "gain": 3, "drc": 3, "clip": 4,
          "resample": 5, "g711u": 6, "g711a": 6, "gsm": 6, "g726": 6, "g722": 6, "opus": 6, "mp3": 6, "aac": 6, "packetloss": 7}
_CODECS = {"g711u", "g711a", "gsm", "g726", "g722", "opus", "mp3", "aac"}


def sample_chain6(key: str, max_ops: int = 3) -> list[str]:
    r = a5.rng_for("p6chain", key)
    ops = list(OPS6)
    k = int(r.integers(1, max_ops + 1))
    chosen: list[str] = []
    for op in r.permutation(ops):
        if len(chosen) == k:
            break
        if op in _CODECS and any(c in _CODECS for c in chosen):
            continue
        if op.startswith("room") and any(c.startswith("room") for c in chosen):
            continue
        chosen.append(str(op))
    return sorted(chosen, key=lambda o: _STAGE[o])


def apply_chain6(x: np.ndarray, ops: list[str], key: str) -> np.ndarray:
    y = np.asarray(x, np.float32)
    for op in ops:
        y = OPS6[op](y, a5.rng_for("p6op", key, op))
    return np.clip(y, -1, 1).astype(np.float32)


# ---------------------------------------------------------------- named evaluation conditions
def _c(fn):
    return lambda x, k: np.clip(fn(np.asarray(x, np.float32), a5.rng_for("p6cond", k)), -1, 1).astype(np.float32)


CONDITIONS6 = {
    "clean": lambda x, k: np.asarray(x, np.float32),
    "g711u": _c(g711u), "g711a": _c(g711a), "gsm": _c(gsm), "g726": _c(g726), "cell_chain": _c(cell_chain),
    "g722": _c(g722), "opus_nb8": _c(opus_nb8), "opus12": _c(lambda x, r: _codec(x, ["-c:a", "libopus", "-b:a", "12k"], "ogg")),
    "babble15": _c(lambda x, r: noise_real(x, r, "babb", 15.0)), "tv10": _c(lambda x, r: noise_real(x, r, "tele", 10.0)),
    "music10": _c(lambda x, r: noise_real(x, r, "musi", 10.0)),
    "room_real": _c(room_real), "speakerphone": _c(speakerphone),
}
GROUPS6 = {"clean": ["clean"], "telephone": ["g711u", "g711a", "gsm", "g726", "cell_chain"], "voip": ["g722", "opus_nb8", "opus12"],
           "noise": ["babble15", "tv10", "music10"], "room": ["room_real", "speakerphone"]}


def group_of6(cond: str) -> str:
    for g, cs in GROUPS6.items():
        if cond in cs:
            return g
    return cond


def conditions_for(key: str, k: int) -> list[str]:
    """Deterministic subset of k named conditions for one window: always 'clean', then one
    condition from each other group in a key-dependent order (so every group gets coverage)."""
    r = a5.rng_for("p6condset", key)
    groups = [g for g in GROUPS6 if g != "clean"]
    r.shuffle(groups)
    out = ["clean"]
    for g in groups[: max(0, k - 1)]:
        cs = GROUPS6[g]
        out.append(cs[int(r.integers(len(cs)))])
    return out
