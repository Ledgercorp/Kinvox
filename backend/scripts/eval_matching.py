"""Measure how well the voiceprint matcher separates speakers.

This is the tool for validating the core technical assumption. Point it at a
folder of recordings laid out one sub-folder per speaker:

    data/
      alice/  enroll.wav  call1.wav  call2.m4a->(convert to wav/flac first)
      bob/    ...

For each speaker the first file (sorted by name) is the enrollment clip and
the rest are trials. Every trial is scored against every enrolled speaker, so
you get genuine (same speaker) and impostor (different speaker) score
distributions, the equal error rate, and error rates at the current threshold.

    python -m scripts.eval_matching data/ [--telephone] [--threshold 0.75]

--telephone band-limits trials to 300-3400 Hz at 8 kHz to approximate how a
voice sounds after passing through a phone call.
LibriSpeech dev-clean (openslr.org/12) or VoxCeleb1 test are good public sets.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings  # noqa: E402
from app.voice import ResemblyzerEmbedder, cosine  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".ogg"}


def load(path: Path) -> tuple[np.ndarray, int]:
    wav, sr = sf.read(path, dtype="float32", always_2d=True)
    return wav.mean(axis=1), sr


def telephone(wav: np.ndarray, sr: int) -> tuple[np.ndarray, int]:
    import librosa

    narrow = librosa.resample(wav, orig_sr=sr, target_sr=8000)
    spec = np.fft.rfft(narrow)
    freqs = np.fft.rfftfreq(len(narrow), 1 / 8000)
    spec[(freqs < 300) | (freqs > 3400)] = 0
    return np.fft.irfft(spec, n=len(narrow)).astype(np.float32), 8000


def eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Return (equal error rate, threshold where it occurs)."""
    best_gap, best_rate, best_t = 2.0, 1.0, 0.0
    for t in np.unique(np.concatenate([genuine, impostor])):
        far, frr = np.mean(impostor >= t), np.mean(genuine < t)
        if abs(far - frr) < best_gap:
            best_gap, best_rate, best_t = abs(far - frr), (far + frr) / 2, float(t)
    return best_rate, best_t


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--telephone", action="store_true", help="simulate phone-line audio for trials")
    ap.add_argument("--threshold", type=float, default=get_settings().match_threshold)
    args = ap.parse_args()

    embedder = ResemblyzerEmbedder()
    enrolled: dict[str, np.ndarray] = {}
    trials: list[tuple[str, str, np.ndarray]] = []

    for spk_dir in sorted(p for p in args.data.iterdir() if p.is_dir()):
        files = sorted(p for p in spk_dir.iterdir() if p.suffix.lower() in AUDIO_EXT)
        if len(files) < 2:
            print(f"skip {spk_dir.name}: need an enrollment clip plus at least one trial")
            continue
        enrolled[spk_dir.name] = embedder.embed(*load(files[0])).vector
        for f in files[1:]:
            wav, sr = load(f)
            if args.telephone:
                wav, sr = telephone(wav, sr)
            trials.append((spk_dir.name, f.name, embedder.embed(wav, sr).vector))

    if len(enrolled) < 2:
        sys.exit("Need at least two speakers.")

    genuine, impostor = [], []
    print(f"\n{'trial':40s} {'true speaker':>14s}  best match (score)")
    for spk, name, vec in trials:
        scores = {other: cosine(vec, ev) for other, ev in enrolled.items()}
        for other, s in scores.items():
            (genuine if other == spk else impostor).append(s)
        best = max(scores, key=scores.get)
        mark = "" if best == spk else "  <-- wrong"
        print(f"{spk + '/' + name:40s} {scores[spk]:14.3f}  {best} ({scores[best]:.3f}){mark}")

    g, i = np.array(genuine), np.array(impostor)
    rate, t_eer = eer(g, i)
    t = args.threshold
    print(f"\ngenuine  n={len(g):4d} mean={g.mean():.3f} min={g.min():.3f}")
    print(f"impostor n={len(i):4d} mean={i.mean():.3f} max={i.max():.3f}")
    print(f"EER {rate:.1%} at threshold {t_eer:.3f}")
    print(f"At threshold {t:.2f}: false accept {np.mean(i >= t):.1%}, false reject {np.mean(g < t):.1%}")


if __name__ == "__main__":
    main()
