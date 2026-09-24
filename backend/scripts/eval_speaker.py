"""Speaker-verifier challenger comparison (Phase 4, P4-B).

Compares embedders on the DEVELOPMENT partitions only (train + calib; the final fold is never
touched here): genuine-vs-impostor EER per channel condition, clone acceptance at each
embedder's own operating points, degradation from clean to degraded channels, latency and
memory. Speaker-level statistics use a cluster bootstrap over speakers.

    python -m scripts.eval_speaker eval_data --embedders resemblyzer,campplus-voxceleb,titanet-large

Nothing here changes calibration; it informs the choice of embedder for a future calibration.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.authn.channel import SR, telephone  # noqa: E402
from app.authn.tdcf import eer as eer_of  # noqa: E402
from app.voice import ResemblyzerEmbedder, SherpaSpeakerEmbedder  # noqa: E402
from scripts.eval_matching import CONDITIONS, discover, load  # noqa: E402

DEV_PARTS = ("train", "calib")


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def make_embedder(name: str):
    return ResemblyzerEmbedder() if name == "resemblyzer" else SherpaSpeakerEmbedder(name, 4)


def threshold_at_far(gen: np.ndarray, imp: np.ndarray, far: float) -> float:
    """Smallest threshold at which impostor acceptance <= far."""
    return float(np.quantile(imp, 1 - far)) if len(imp) else float("nan")


def cluster_bootstrap(per_speaker: dict[str, tuple[int, int]], n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95 % CI of an acceptance rate resampling speakers (clusters), not clips."""
    rng = np.random.default_rng(seed)
    spk = list(per_speaker)
    if not spk:
        return float("nan"), float("nan")
    rates = []
    for _ in range(n):
        pick = rng.choice(len(spk), len(spk), replace=True)
        a = sum(per_speaker[spk[i]][0] for i in pick)
        t = sum(per_speaker[spk[i]][1] for i in pick)
        rates.append(a / t if t else 0.0)
    return float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--embedders", default="resemblyzer,campplus-voxceleb,titanet-large")
    ap.add_argument("--conditions", default="clean,telephone,opus_7kbps,noise_10db")
    ap.add_argument("--max-trial-s", type=float, default=8.0)
    ap.add_argument("--cache", type=Path, default=Path("eval_cache/speaker"))
    ap.add_argument("--out", type=Path, default=Path("eval_reports/speaker_challenger.json"))
    args = ap.parse_args()
    conditions = args.conditions.split(",")
    args.cache.mkdir(parents=True, exist_ok=True)

    enroll_files, clips = discover(args.data)
    dev_speakers = sorted(s for s in enroll_files if _part(s) in DEV_PARTS)
    clips = [c for c in clips if c.speaker in dev_speakers and c.kind in ("bonafide", "clone", "clone_challenge")]
    print(f"development speakers: {len(dev_speakers)}, clips: {len(clips)} "
          f"({sum(c.kind == 'bonafide' for c in clips)} bonafide, {sum(c.kind != 'bonafide' for c in clips)} clone)")

    report: dict = {"speakers": len(dev_speakers), "clips": len(clips), "conditions": conditions, "embedders": {}}
    for name in args.embedders.split(","):
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        t0 = time.perf_counter()
        emb = make_embedder(name)
        load_s = time.perf_counter() - t0
        cache_file = args.cache / f"{emb.name.replace('/', '_')}.npz"
        store: dict[str, np.ndarray] = dict(np.load(cache_file)) if cache_file.exists() else {}

        def embed(key: str, wav: np.ndarray) -> np.ndarray:
            if key not in store:
                store[key] = emb.embed(wav, SR).vector.astype(np.float32)
            return store[key]

        # enrolment (wideband and narrowband voiceprints, as the app does)
        vps = {}
        for spk in dev_speakers:
            wav = np.concatenate([load(f) for f in enroll_files[spk]])
            vps[spk] = {"wide": embed(f"enroll|{spk}|wide", wav), "narrow": embed(f"enroll|{spk}|narrow", telephone(wav))}
        # trials
        lat = []
        scores = defaultdict(list)  # (condition, kind, generator) -> [(speaker, target_speaker, score)]
        for i, c in enumerate(clips):
            base = load(c.path, args.max_trial_s)
            for cond in conditions:
                wav = CONDITIONS[cond](base)
                key = f"{cond}|{c.path.relative_to(args.data)}"
                t1 = time.perf_counter()
                v = embed(key, wav)
                if key not in store or t1 != 0:
                    pass
                lat.append(time.perf_counter() - t1)
                ref_kind = "narrow" if cond == "telephone" else "wide"
                if c.kind == "bonafide":
                    for spk in dev_speakers:  # target + every impostor pairing
                        scores[(cond, "genuine" if spk == c.speaker else "impostor", None)].append((c.speaker, spk, cosine(v, vps[spk][ref_kind])))
                else:
                    scores[(cond, c.kind, c.generator)].append((c.speaker, c.speaker, cosine(v, vps[c.speaker][ref_kind])))
            if i % 50 == 0:
                print(f"  {name}: {i}/{len(clips)}", flush=True)
        np.savez(cache_file, **store)
        rss1 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        res: dict = {"model": emb.name, "hash": emb.hash, "load_seconds": round(load_s, 2),
                     "embed_ms_median": round(1000 * float(np.median(lat)), 1) if lat else None,
                     "rss_delta_mb": round((rss1 - rss0) / 1024, 1), "by_condition": {}}
        for cond in conditions:
            gen = np.array([s for _, _, s in scores[(cond, "genuine", None)]])
            imp = np.array([s for _, _, s in scores[(cond, "impostor", None)]])
            e, thr_eer = eer_of(gen, imp)
            thr_005 = threshold_at_far(gen, imp, 0.005)
            frr_005 = float(np.mean(gen < thr_005)) if len(gen) else float("nan")
            row = {"n_genuine": int(len(gen)), "n_impostor": int(len(imp)), "eer": round(float(e), 4),
                   "threshold_eer": round(float(thr_eer), 4), "threshold_far_0.5pct": round(thr_005, 4),
                   "frr_at_far_0.5pct": round(frr_005, 4), "clones": {}}
            for (cnd, kind, g), rows in scores.items():
                if cnd != cond or kind == "genuine" or kind == "impostor":
                    continue
                sc = np.array([s for _, _, s in rows])
                per_spk: dict[str, tuple[int, int]] = defaultdict(lambda: (0, 0))
                for spk, _, s in rows:
                    a, t = per_spk[spk]
                    per_spk[spk] = (a + int(s >= thr_005), t + 1)
                lo, hi = cluster_bootstrap(dict(per_spk))
                row["clones"][f"{kind}/{g}"] = {
                    "n": int(len(sc)), "speakers": len(per_spk),
                    "accept_at_far_0.5pct": round(float(np.mean(sc >= thr_005)), 4), "ci95_speaker_bootstrap": [round(lo, 4), round(hi, 4)],
                    "accept_at_eer": round(float(np.mean(sc >= thr_eer)), 4),
                    "median_score": round(float(np.median(sc)), 4),
                    "median_genuine_score": round(float(np.median(gen)), 4),
                }
            res["by_condition"][cond] = row
        report["embedders"][name] = res
        print(json.dumps({name: {c: {k: v for k, v in r.items() if k != "clones"} for c, r in res["by_condition"].items()}}, indent=1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1))
    print("wrote", args.out)


def _part(speaker: str) -> str:
    from scripts.partition import partition_of

    return partition_of(speaker)


if __name__ == "__main__":
    main()
