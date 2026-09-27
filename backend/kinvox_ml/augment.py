"""Channel augmentation for Kinvox-CM. Deterministic: the same (clip id, variant) always yields
the same chain and the same audio (ffmpeg encoders are deterministic for fixed settings).

These are *simulated* channels. None of them is physical replay (loudspeaker -> air ->
microphone); that stays a separate, uncollected category (docs/REPLAY.md).

Operations (each returns 16 kHz float32 of the same length):
    telephone   8 kHz, 300-3400 Hz band-pass, mu-law
    cellular    8 kHz narrowband + Opus 6-8 kbps (AMR-style bitrate; no AMR encoder available)
    opus        Opus 8-32 kbps (ffmpeg libopus)
    mp3         MP3 16-64 kbps (ffmpeg libmp3lame)
    aac         AAC 24-64 kbps (ffmpeg native aac)
    resample    round trip through 8 / 11.025 / 22.05 kHz
    packetloss  20 ms frames dropped (zeroed or repeated) with 2-10 % probability
    clip        hard clipping at 0.3-0.8 of peak
    gain        -12 .. +6 dB
    noise       MS-SNSD CC0/BY-SA noise or coloured noise at 5-25 dB SNR
    room        pyroomacoustics shoebox RIR, RT60 0.15-0.8 s
    speaker     speakerphone-like: 250-7000 Hz band, resonant peak, soft saturation
    mic         random microphone EQ (3 peaking biquads, +-6 dB)
    denoise     spectral gating (what phone noise suppression does to speech)
    drc         dynamic-range compression, ratio 2-8
"""

from __future__ import annotations

import hashlib
import io
import subprocess
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from .audio import SR

OPS = ("telephone", "cellular", "opus", "mp3", "aac", "resample", "packetloss", "clip", "gain", "noise", "room",
       "speaker", "mic", "denoise", "drc")
CODEC_OPS = {"telephone", "cellular", "opus", "mp3", "aac"}


def rng_for(*keys) -> np.random.Generator:
    h = hashlib.sha256("|".join(map(str, keys)).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _fit(y: np.ndarray, n: int) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def _resample(x: np.ndarray, a: int, b: int) -> np.ndarray:
    from math import gcd

    g = gcd(a, b)
    return signal.resample_poly(x, b // g, a // g).astype(np.float32)


def _ffmpeg(x: np.ndarray, args: list[str], fmt: str, sr: int = SR) -> np.ndarray:
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, np.clip(x, -1, 1), sr, format="WAV", subtype="PCM_16")
    enc = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "wav", "-i", "pipe:0", *args, "-f", fmt, "pipe:1"],
                         input=buf.getvalue(), capture_output=True, check=True).stdout
    demux = {"adts": "aac"}.get(fmt, fmt)
    dec = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", demux, "-i", "pipe:0", "-ar", str(sr), "-ac", "1", "-f", "wav", "pipe:1"],
                         input=enc, capture_output=True, check=True).stdout
    y, _ = sf.read(io.BytesIO(dec), dtype="float32")
    return y


def telephone(x, r):
    n = len(x)
    y = _resample(x, SR, 8000)
    b, a = signal.butter(4, [300 / 4000, 3400 / 4000], "band")
    y = signal.lfilter(b, a, y)
    mu = 255.0
    y = np.sign(y) * np.log1p(mu * np.abs(np.clip(y, -1, 1))) / np.log1p(mu)
    y = np.round(y * 127) / 127
    y = np.sign(y) * (np.power(1 + mu, np.abs(y)) - 1) / mu
    return _fit(_resample(y.astype(np.float32), 8000, SR), n)


def cellular(x, r):
    n = len(x)
    y = _resample(x, SR, 8000)
    b, a = signal.butter(4, [300 / 4000, 3400 / 4000], "band")
    y = signal.lfilter(b, a, y).astype(np.float32)
    y = _ffmpeg(y, ["-c:a", "libopus", "-b:a", f"{int(r.integers(6, 9))}k", "-application", "voip"], "ogg", sr=8000)
    return _fit(_resample(y, 8000 if len(y) else SR, SR) if len(y) else x, n)


def opus(x, r):
    return _fit(_ffmpeg(x, ["-c:a", "libopus", "-b:a", f"{int(r.choice([8, 12, 16, 24, 32]))}k"], "ogg"), len(x))


def mp3(x, r):
    return _fit(_ffmpeg(x, ["-c:a", "libmp3lame", "-b:a", f"{int(r.choice([16, 24, 32, 48, 64]))}k"], "mp3"), len(x))


def aac(x, r):
    return _fit(_ffmpeg(x, ["-c:a", "aac", "-b:a", f"{int(r.choice([24, 32, 48, 64]))}k"], "adts"), len(x))


def resample(x, r):
    mid = int(r.choice([8000, 11025, 22050]))
    return _fit(_resample(_resample(x, SR, mid), mid, SR), len(x))


def packetloss(x, r):
    y = x.copy()
    f = SR // 50
    p = float(r.uniform(0.02, 0.10))
    repeat = bool(r.integers(0, 2))
    for i in range(f, len(y) - f, f):
        if r.random() < p:
            y[i:i + f] = y[i - f:i] if repeat else 0.0
    return y


def clip(x, r):
    t = float(r.uniform(0.3, 0.8)) * (float(np.max(np.abs(x))) or 1.0)
    return np.clip(x, -t, t)


def gain(x, r):
    return np.clip(x * 10 ** (float(r.uniform(-12, 6)) / 20), -1, 1).astype(np.float32)


_NOISE_CACHE: list[np.ndarray] | None = None


def _noise_bank() -> list[np.ndarray]:
    global _NOISE_CACHE
    if _NOISE_CACHE is None:
        from .audio import load
        from .registry import MSSNSD

        files = sorted((MSSNSD / "noise_train").glob("*.wav"))
        _NOISE_CACHE = [load(f) for f in files if f.stat().st_size > 10_000]
    return _NOISE_CACHE


def noise(x, r):
    snr = float(r.uniform(5, 25))
    bank = _noise_bank()
    if bank and r.random() < 0.8:
        nz = bank[int(r.integers(0, len(bank)))]
        if len(nz) < len(x):
            nz = np.tile(nz, int(np.ceil(len(x) / len(nz))))
        s = int(r.integers(0, len(nz) - len(x) + 1))
        nz = nz[s:s + len(x)]
    else:  # coloured noise, exponent -2..0 (brown..white)
        spec = np.fft.rfft(r.standard_normal(len(x)))
        f = np.maximum(np.arange(len(spec)), 1)
        nz = np.fft.irfft(spec / f ** (float(r.uniform(0, 1))), n=len(x)).astype(np.float32)
    ps, pn = float(np.mean(x ** 2)) + 1e-12, float(np.mean(nz ** 2)) + 1e-12
    return np.clip(x + nz * np.sqrt(ps / (pn * 10 ** (snr / 10))), -1, 1).astype(np.float32)


def room(x, r):
    import pyroomacoustics as pra

    dims = [float(r.uniform(3, 8)), float(r.uniform(3, 7)), float(r.uniform(2.4, 3.5))]
    rt60 = float(r.uniform(0.15, 0.8))
    try:
        e_abs, max_order = pra.inverse_sabine(rt60, dims)
    except ValueError:
        e_abs, max_order = 0.5, 10
    rm = pra.ShoeBox(dims, fs=SR, materials=pra.Material(e_abs), max_order=min(max_order, 12))
    pos = lambda: [float(r.uniform(0.5, d - 0.5)) for d in dims[:2]] + [float(r.uniform(1.0, 1.8))]
    rm.add_source(pos())
    rm.add_microphone(np.array(pos())[:, None])
    rm.compute_rir()
    h = np.asarray(rm.rir[0][0], dtype=np.float32)
    y = signal.fftconvolve(x, h)[: len(x)]
    m = float(np.max(np.abs(y))) or 1.0
    return (y / m * float(np.max(np.abs(x)) or 0.5)).astype(np.float32)


def speaker(x, r):
    b, a = signal.butter(3, [float(r.uniform(200, 350)) / (SR / 2), float(r.uniform(5000, 7500)) / (SR / 2)], "band")
    y = signal.lfilter(b, a, x)
    y = _peaking(y, float(r.uniform(800, 2500)), float(r.uniform(4, 9)), 2.0)
    return np.tanh(y * float(r.uniform(1.0, 2.5))).astype(np.float32) * 0.8


def _peaking(x, f0, gain_db, q):
    A = 10 ** (gain_db / 40)
    w = 2 * np.pi * f0 / SR
    al = np.sin(w) / (2 * q)
    b = [1 + al * A, -2 * np.cos(w), 1 - al * A]
    a = [1 + al / A, -2 * np.cos(w), 1 - al / A]
    return signal.lfilter(b, a, x)


def mic(x, r):
    y = x
    for _ in range(3):
        y = _peaking(y, float(np.exp(r.uniform(np.log(100), np.log(7000)))), float(r.uniform(-6, 6)), float(r.uniform(0.5, 2)))
    return np.clip(y, -1, 1).astype(np.float32)


def denoise(x, r):
    f, t, Z = signal.stft(x, SR, nperseg=512)
    mag = np.abs(Z)
    floor = np.percentile(mag, 20, axis=1, keepdims=True) * float(r.uniform(1.0, 2.5))
    g = np.clip(1 - floor / (mag + 1e-8), 0.05, 1.0)
    _, y = signal.istft(Z * g, SR, nperseg=512)
    return _fit(y, len(x))


def drc(x, r):
    ratio, thr = float(r.uniform(2, 8)), float(r.uniform(-30, -12))
    env = np.abs(signal.hilbert(x))
    env = signal.lfilter([0.01], [1, -0.99], env) + 1e-6
    db = 20 * np.log10(env)
    g = np.where(db > thr, (thr + (db - thr) / ratio) - db, 0.0)
    y = x * 10 ** (g / 20)
    m = float(np.max(np.abs(y))) or 1.0
    return (y / m * 0.9).astype(np.float32)


FUNCS = {name: globals()[name] for name in OPS}


@dataclass
class Chain:
    ops: list[str]
    key: str

    def to_dict(self) -> dict:
        return {"ops": self.ops, "key": self.key}


def sample_chain(key: str, max_ops: int = 3, allow: tuple[str, ...] = OPS) -> Chain:
    """1..max_ops distinct ops in a physically sensible order (room/speaker before codecs,
    at most one codec)."""
    r = rng_for("chain", key)
    k = int(r.integers(1, max_ops + 1))
    pool = [o for o in allow]
    chosen: list[str] = []
    while len(chosen) < k and pool:
        o = pool.pop(int(r.integers(0, len(pool))))
        if o in CODEC_OPS and any(c in CODEC_OPS for c in chosen):
            continue
        chosen.append(o)
    order = ["room", "speaker", "mic", "noise", "gain", "drc", "denoise", "clip", "resample", "telephone", "cellular", "opus", "mp3", "aac", "packetloss"]
    return Chain(sorted(chosen, key=order.index), key)


def apply(x: np.ndarray, chain: Chain) -> np.ndarray:
    y = np.asarray(x, dtype=np.float32)
    for op in chain.ops:
        y = FUNCS[op](y, rng_for(chain.key, op))
        y = np.nan_to_num(y).astype(np.float32)
    return _fit(y, len(x))


def apply_named(x: np.ndarray, op: str, key: str) -> np.ndarray:
    """One named condition (used by evaluation, e.g. 'telephone', 'opus')."""
    return _fit(FUNCS[op](np.asarray(x, dtype=np.float32), rng_for(key, op)), len(x))


# --------------------------------------------------------------------------- named evaluation conditions
# Fixed parameters so each reported row is one well-defined channel (docs/KINVOX_CM_SECURITY_BAR.md).

def _noise_at(x: np.ndarray, snr: float, key: str) -> np.ndarray:
    r = rng_for(key, "noise-cond")
    bank = _noise_bank()
    nz = bank[int(r.integers(0, len(bank)))] if bank else r.standard_normal(len(x)).astype(np.float32)
    if len(nz) < len(x):
        nz = np.tile(nz, int(np.ceil(len(x) / len(nz))))
    s = int(r.integers(0, len(nz) - len(x) + 1))
    nz = nz[s:s + len(x)]
    ps, pn = float(np.mean(x ** 2)) + 1e-12, float(np.mean(nz ** 2)) + 1e-12
    return np.clip(x + nz * np.sqrt(ps / (pn * 10 ** (snr / 10))), -1, 1).astype(np.float32)


CONDITIONS = {
    "clean": lambda x, k: np.asarray(x, dtype=np.float32),
    "telephone": lambda x, k: telephone(np.asarray(x, dtype=np.float32), rng_for(k, "telephone")),
    "opus12": lambda x, k: _fit(_ffmpeg(x, ["-c:a", "libopus", "-b:a", "12k"], "ogg"), len(x)),
    "aac32": lambda x, k: _fit(_ffmpeg(x, ["-c:a", "aac", "-b:a", "32k"], "adts"), len(x)),
    "mp332": lambda x, k: _fit(_ffmpeg(x, ["-c:a", "libmp3lame", "-b:a", "32k"], "mp3"), len(x)),
    "noise20": lambda x, k: _noise_at(np.asarray(x, dtype=np.float32), 20.0, k),
    "noise10": lambda x, k: _noise_at(np.asarray(x, dtype=np.float32), 10.0, k),
}
CONDITION_GROUPS = {"clean": ["clean"], "telephone": ["telephone"], "codec": ["opus12", "aac32", "mp332"], "noise": ["noise20", "noise10"]}


def apply_condition(x: np.ndarray, condition: str, key: str) -> np.ndarray:
    return np.nan_to_num(CONDITIONS[condition](x, key)).astype(np.float32)
