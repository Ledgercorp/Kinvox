"""Measure inference time and memory of every component on this machine.

    python -m scripts.benchmark [--clip path.wav] [--repeat 3]

Reports per-component latency (median of repeats) for an 8 s clip, the total
for one /api/verify-equivalent pass, peak RSS, and whether a GPU was usable.
"""

import argparse
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def rss_mb() -> float:
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def timed(fn, repeat):
    ts = []
    for _ in range(repeat):
        t = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t)
    return statistics.median(ts)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", type=Path)
    ap.add_argument("--repeat", type=int, default=3)
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()

    import torch

    from app.authn.antispoof import AasistDetector
    from app.authn.challenge import WhisperRecognizer, check_response
    from app.authn.channel import SR, telephone
    from app.authn.quality import measure
    from app.voice import ResemblyzerEmbedder

    gpu = torch.cuda.is_available()
    print(f"torch {torch.__version__}, cuda available: {gpu}, threads: {args.threads}")
    if args.clip:
        import librosa

        wav, _ = librosa.load(args.clip, sr=SR, duration=8.0)
    else:
        rng = np.random.default_rng(0)
        t = np.arange(8 * SR) / SR
        wav = (0.3 * np.sin(2 * np.pi * 140 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 3 * t)) + 0.01 * rng.standard_normal(len(t))).astype(np.float32)
    print(f"clip: {len(wav) / SR:.1f}s\n")
    base = rss_mb()
    rows = []

    t = time.perf_counter()
    emb = ResemblyzerEmbedder()
    rows.append(("resemblyzer load", time.perf_counter() - t, rss_mb()))
    rows.append(("resemblyzer embed (silence-trimmed)", timed(lambda: emb.embed(wav, SR), args.repeat), rss_mb()))
    rows.append(("quality measure (vad+snr+bandwidth)", timed(lambda: measure(wav), args.repeat), rss_mb()))
    rows.append(("telephone simulation", timed(lambda: telephone(wav), args.repeat), rss_mb()))
    dets = []
    for v in ("aasist", "aasist-l"):
        t = time.perf_counter()
        d = AasistDetector(v, threads=args.threads)
        rows.append((f"{v} load", time.perf_counter() - t, rss_mb()))
        rows.append((f"{v} score (8s = 3 windows)", timed(lambda d=d: d.score(wav), args.repeat), rss_mb()))
        dets.append(d)
    asr = None
    for v in ("whisper-tiny.en", "whisper-base.en"):
        try:
            t = time.perf_counter()
            r = WhisperRecognizer(v, threads=args.threads)
            rows.append((f"{v} load", time.perf_counter() - t, rss_mb()))
            rows.append((f"{v} transcribe + match", timed(lambda r=r: check_response(r, "apple river table 47", wav), args.repeat), rss_mb()))
            asr = asr or r
        except Exception as exc:
            rows.append((f"{v}", float("nan"), rss_mb()))
            print(f"  {v}: not available ({exc})")

    def full_verify():
        emb.embed(wav, SR)
        measure(wav)
        for d in dets:
            d.score(wav)
        if asr:
            check_response(asr, "apple river table 47", wav)

    rows.append(("TOTAL one verify pass (speaker + quality + 2 spoof + asr)", timed(full_verify, args.repeat), rss_mb()))
    rows.append(("replay analysis", 0.0, rss_mb()))  # no detector deployed

    print(f"{'component':60s} {'median s':>9s} {'peak RSS MB':>12s}")
    for name, sec, mem in rows:
        print(f"{name:60s} {sec:9.3f} {mem:12.0f}")
    print(f"\nbaseline RSS before models: {base:.0f} MB; device: {'GPU' if gpu else 'CPU only'}")


if __name__ == "__main__":
    main()
