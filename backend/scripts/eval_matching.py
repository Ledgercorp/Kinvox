"""Kinvox evaluation harness: speaker verification, spoof detection and the
combined authentication decision, measured separately so a strong subsystem
cannot hide a weak one.

    python -m scripts.build_eval_set --resemblyzer ../path/to/Resemblyzer --espeak
    python -m scripts.eval_matching eval_data --write-calibration app/authn/calibration.json

Dataset layout: see scripts/build_eval_set.py. Trial categories:

    A  enrolled person, genuine speech        (bonafide/ of the target speaker)
    B  different person, genuine speech       (bonafide/ of any other speaker)
    C  AI clone of the enrolled person        (clone/ of the target speaker)   <- the key attack
    D  AI voice of someone else               (clone/ of other speakers, synthetic/)
    R  replay of the enrolled person          (replay/ of the target speaker, if provided)

Every trial clip is also passed through channel conditions (telephone, lossy
codecs, additive noise). Enrollment audio is always clean, as in the product.

Speakers are split into a calibration fold and a held-out evaluation fold by a
hash of the speaker id. Thresholds are derived on the calibration fold only;
all reported results are on the held-out fold. Speakers that have clone/ or
replay/ audio are always put in the held-out fold so attack results are never
in-sample for speaker thresholds.

Metrics:
  speaker   EER, FAR (B accepted), FRR (A rejected) at the profile threshold,
            and clone speaker-acceptance (C that passes the speaker check alone)
  spoof     EER, BPCER (genuine flagged / not cleared), APCER (spoof cleared / not flagged)
  combined  outcome distribution per category; acceptance = "likely_authentic",
            with a Wilson 95% upper bound so small samples are not over-read
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import replace
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.authn.antispoof import AasistDetector, SpoofResult  # noqa: E402
from app.authn.calibration import Calibration, Profile  # noqa: E402
from app.authn.channel import SR, add_noise, codec_roundtrip, resample, telephone  # noqa: E402
from app.authn.engine import LIKELY_AUTHENTIC, decide  # noqa: E402
from app.authn.quality import AudioQuality, classify, measure  # noqa: E402
from app.voice import ResemblyzerEmbedder, cosine  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}

CONDITIONS = {
    "clean": lambda w: w,
    "telephone": telephone,
    "opus_7kbps": lambda w: codec_roundtrip(w, "OGG", "OPUS", 1.0),
    "mp3_27kbps": lambda w: codec_roundtrip(w, "MP3", "MPEG_LAYER_III", 0.9),
    "noise_20db": lambda w: add_noise(w, 20),
    "noise_10db": lambda w: add_noise(w, 10),
    "noise_5db": lambda w: add_noise(w, 5),
    "noise_0db": lambda w: add_noise(w, 0),
}
NOISE_LEVELS = [("noise_20db", 20), ("noise_10db", 10), ("noise_5db", 5), ("noise_0db", 0)]

# Operating-point targets. These are product/security choices, stated up front;
# the thresholds themselves are then read off measured score distributions.
TARGETS = {
    "speaker_far": 0.01,  # at most 1% of other people's genuine speech passes the speaker check
    "speaker_frr_for_reject": 0.01,  # "does not match" wrongly said to at most 1% of genuine calls
    "spoof_bpcer_clear": 0.10,  # at most 10% of genuine clips fail to clear the spoof check
    "spoof_bpcer_flag": 0.01,  # at most 1% of genuine clips are labelled "possible AI voice"
    # "does not match" may be reported on a channel once its reject threshold rests on this many genuine trials
    "speaker_reject_min_genuine": 100,
    # "possible AI voice" may be reported on a channel once BPCER there is measured on this many genuine clips
    "spoof_flag_min_bonafide": 100,
    # "likely authentic" may be reported on a channel only once clone resistance is measured on at least this
    # many clips of AI clones of enrolled speakers (category C; toy synthetic voices do not count) AND the
    # 95% upper bound of clones clearing the spoof check is at or below the given rate.
    "clone_validation_min_clips": 50,
    "clone_validation_max_accept_upper": 0.05,
    # Noise floors: audio is "degraded" (cannot be verified) once the tested noise level makes speaker EER
    # rise more than this many points above clean, or genuine "AI" false alarms exceed 2x spoof_bpcer_flag;
    # "poor" (not analysed) once speaker EER or genuine "AI" false alarms exceed 10%.
    # (A first rule, EER > 1.5x clean + 1pt, labelled 29.5% of clean audiobook clips "noisy"; see EVALUATION.md.)
    "quality_degraded_eer_increase": 0.02,
    "quality_poor_rate": 0.10,
    "min_speech_s": 2.0,
    "enroll_min_speech_s": 8.0,
}


# ----------------------------------------------------------------------------- data


@dataclass
class Clip:
    path: Path
    speaker: str | None  # owner of the folder it came from (None for synthetic/)
    kind: str  # bonafide | clone | synthetic | replay


def discover(root: Path) -> tuple[dict[str, list[Path]], list[Clip]]:
    enroll, clips = {}, []
    for spk_dir in sorted((root / "speakers").iterdir()):
        if not spk_dir.is_dir():
            continue
        files = lambda sub: sorted(p for p in (spk_dir / sub).glob("*") if p.suffix.lower() in AUDIO_EXT)  # noqa: E731
        if files("enroll"):
            enroll[spk_dir.name] = files("enroll")
        for kind in ("bonafide", "clone", "replay"):
            clips += [Clip(p, spk_dir.name, kind) for p in files(kind)]
    if (root / "synthetic").exists():
        clips += [Clip(p, None, "synthetic") for p in sorted((root / "synthetic").glob("*")) if p.suffix.lower() in AUDIO_EXT]
    return enroll, clips


def load(path: Path, max_s: float | None = None) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=SR, mono=True, duration=max_s)
    return wav.astype(np.float32)


def fold_of(speaker: str | None, attack_speakers: set[str], key: str = "") -> str:
    if speaker in attack_speakers:
        return "eval"
    h = hashlib.sha1((speaker or key).encode()).digest()[0]
    return "calib" if h % 2 == 0 else "eval"


# ----------------------------------------------------------------------------- features


class FeatureCache:
    def __init__(self, root: Path, embedder, detector, max_trial_s: float):
        self.root = root
        self.embedder, self.detector, self.max_trial_s = embedder, detector, max_trial_s
        root.mkdir(parents=True, exist_ok=True)

    def get(self, clip_path: Path, condition: str) -> dict:
        key = hashlib.sha1(
            f"{clip_path.resolve()}|{condition}|{self.max_trial_s}|{self.embedder.name}|{self.detector.name}".encode()
        ).hexdigest()
        f = self.root / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        wav = CONDITIONS[condition](load(clip_path, self.max_trial_s))
        emb = self.embedder.embed(wav, SR)
        q = measure(wav)
        spoof = self.detector.score(wav)
        feat = {
            "emb": emb.vector.tolist(),
            "speech_s": emb.speech_seconds,
            "voiced_s": q.voiced_s,
            "snr_db": q.snr_db,
            "clipping": q.clipping_ratio,
            "hf": q.hf_energy_ratio,
            "duration_s": q.duration_s,
            "spoof": spoof.probability,
            "spoof_max": spoof.max_window,
            "windows": spoof.windows,
        }
        f.write_text(json.dumps(feat))
        return feat


def quality_of(feat: dict, q_thresholds: dict, min_speech: float) -> AudioQuality:
    q = AudioQuality(feat["duration_s"], feat["voiced_s"], feat["snr_db"], feat["clipping"], feat["hf"])
    return classify(q, q_thresholds, min_speech, feat["speech_s"])


# ----------------------------------------------------------------------------- metrics


def eer(genuine, impostor) -> tuple[float, float]:
    g, i = np.asarray(genuine), np.asarray(impostor)
    if len(g) == 0 or len(i) == 0:
        return float("nan"), float("nan")
    best = (2.0, 1.0, 0.0)
    for t in np.unique(np.concatenate([g, i])):
        far, frr = np.mean(i >= t), np.mean(g < t)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2, float(t))
    return best[1], best[2]


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    if n == 0:
        return float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    return min(1.0, (centre + z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom)


def pct(x: float) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


# ----------------------------------------------------------------------------- calibration


def threshold_at_far(impostor, far: float) -> float:
    """Smallest threshold whose false-accept rate is <= far."""
    i = np.sort(np.asarray(impostor))
    k = int(math.floor(far * len(i)))  # number of impostors allowed at/above the threshold
    return float(np.nextafter(i[len(i) - k - 1], np.inf)) if k < len(i) else float(i[0])


def derive_calibration(data, calib_speakers, clone_spoofs, conditions) -> tuple[dict, list[str]]:
    notes = []
    # 1. Channel: telephone-band vs full-band clean genuine speech.
    hf_clean = [f["hf"] for f in data["bonafide_feats"]("clean", calib_speakers) if f["hf"] is not None]
    hf_tel = [f["hf"] for f in data["bonafide_feats"]("telephone", calib_speakers) if f["hf"] is not None]
    lo, hi = max(hf_tel), min(hf_clean)
    if lo < hi:
        nb = math.sqrt(max(lo, 1e-9) * hi)
        notes.append(f"channel: telephone max hf={lo:.2e}, clean min hf={hi:.2e}; separable, threshold = geometric mean {nb:.2e}")
    else:
        cands = sorted(set(hf_clean + hf_tel))
        nb = min(cands, key=lambda t: sum(h > t for h in hf_tel) + sum(h <= t for h in hf_clean))
        notes.append(f"channel: telephone/clean hf distributions overlap; threshold minimises misclassification ({nb:.2e})")

    # 2. Speaker + spoof profiles per channel, first from the clean reference condition of each channel.
    profiles = {}
    for profile, cond, which in (("wideband", "clean", "wide"), ("narrowband", "telephone", "narrow")):
        gen, imp = data["speaker_scores"](cond, calib_speakers, which)
        bona = [f["spoof"] for f in data["bonafide_feats"](cond, calib_speakers)]
        profiles[profile] = derive_profile(gen, imp, bona, clone_spoofs(cond), {"conditions": [cond]})
        notes.append(f"{profile} (reference condition only): {summarise(profiles[profile])}")

    # 3. Noise floors from how the subsystems degrade with SNR (wideband profile).
    wb = profiles["wideband"]
    clean_gen, clean_imp = data["speaker_scores"]("clean", calib_speakers, "wide")
    clean_eer, _ = eer(clean_gen, clean_imp)
    rows = []
    for cond, snr in [(c, s) for c, s in NOISE_LEVELS if c in conditions]:
        g, i = data["speaker_scores"](cond, calib_speakers, "wide")
        e, _ = eer(g, i)
        bona = np.array([f["spoof"] for f in data["bonafide_feats"](cond, calib_speakers)])
        est = float(np.median([f["snr_db"] for f in data["bonafide_feats"](cond, calib_speakers) if f["snr_db"] is not None]))
        rows.append((cond, snr, est, e, float(np.mean(bona >= wb["spoof_flag"])), float(np.mean(bona >= wb["spoof_clear"]))))
    clean_est = float(np.median([f["snr_db"] for f in data["bonafide_feats"]("clean", calib_speakers) if f["snr_db"] is not None]))

    def boundary(bad) -> float:
        if not rows:
            return 0.0  # no noise conditions evaluated: no data-derived floor
        prev_est = clean_est
        for cond, snr, est, e, bflag, bclear in rows:
            if bad(e, bflag, bclear):
                return round((prev_est + est) / 2, 2)
            prev_est = est
        return round(rows[-1][2] - 1.0, 2)  # never failed in the tested range

    degraded = boundary(
        lambda e, bflag, bclear: e > clean_eer + TARGETS["quality_degraded_eer_increase"] or bflag > 2 * TARGETS["spoof_bpcer_flag"]
    )
    poor = boundary(lambda e, bflag, bclear: e > TARGETS["quality_poor_rate"] or bflag > TARGETS["quality_poor_rate"])
    poor = min(poor, degraded)
    notes.append(f"noise: clean EER={clean_eer:.3f}, clean est SNR={clean_est:.1f} dB")
    for r in rows:
        notes.append(f"  {r[0]}: est SNR={r[2]:.1f} dB speaker EER={r[3]:.3f} BPCER@flag={r[4]:.3f} BPCER@clear={r[5]:.3f}")
    notes.append(f"noise floors: degraded below {degraded} dB (est), poor below {poor} dB (est)")

    quality = {
        "narrowband_hf_ratio_max": float(f"{nb:.3e}"),
        "snr_db_degraded": degraded,
        "snr_db_poor": poor,
        # Not data-derived (no clipped recordings in the eval set): conservative product constants.
        "clipping_ratio_degraded": 0.01,
        "clipping_ratio_poor": 0.05,
    }

    # 4. Recalibrate each profile on everything that will actually be routed to it: all tested
    #    conditions (equal weight per condition), calibration fold, clips not rejected as "poor".
    #    The clean-only thresholds above left no grey zone and let noisy genuine speech fall
    #    below "does not match", and let low-bitrate genuine audio trip the "AI" flag.
    for profile in ("wideband", "narrowband"):
        gen, imp, bona, clones, used = data["pooled"](profile, quality)
        if len(gen) < 20 or len(bona) < 20:
            notes.append(f"{profile} pooled: too little data ({len(gen)} genuine, {len(bona)} bona fide); keeping reference thresholds")
            continue
        profiles[profile] = derive_profile(gen, imp, bona, clones, {"conditions": used})
        notes.append(f"{profile} (pooled over {used}): {summarise(profiles[profile])}")
    return {"quality": quality, "profiles": profiles}, notes


def derive_profile(gen, imp, bona, clones, extra: dict) -> dict:
    accept = threshold_at_far(imp, TARGETS["speaker_far"])
    reject = min(float(np.quantile(gen, TARGETS["speaker_frr_for_reject"])), accept)
    clear = float(np.quantile(bona, 1 - TARGETS["spoof_bpcer_clear"]))
    flag = float(np.quantile(bona, 1 - TARGETS["spoof_bpcer_flag"]))
    clones = np.asarray(clones)
    n_cleared = int(np.sum(clones < clear))
    clone_upper = wilson_upper(n_cleared, len(clones)) if len(clones) else float("nan")
    return {
        "speaker_accept": round(accept, 4),
        "speaker_reject": round(reject, 4),
        "spoof_clear": round(clear, 4),
        "spoof_flag": round(flag, 4),
        "speaker_reject_enabled": bool(len(gen) >= TARGETS["speaker_reject_min_genuine"]),
        "spoof_flag_reliable": bool(len(bona) >= TARGETS["spoof_flag_min_bonafide"]),
        "clone_resistance_validated": bool(
            len(clones) >= TARGETS["clone_validation_min_clips"]
            and clone_upper <= TARGETS["clone_validation_max_accept_upper"]
        ),
        "measured": {
            **extra,
            "n_genuine_trials": len(gen),
            "n_impostor_trials": len(imp),
            "n_bonafide_clips": len(bona),
            "n_clone_clips": len(clones),
            "clones_cleared": n_cleared,
            "clone_clear_rate_upper95": None if math.isnan(clone_upper) else round(clone_upper, 4),
        },
    }


def summarise(p: dict) -> str:
    m = p["measured"]
    return (
        f"accept={p['speaker_accept']:.3f} reject={p['speaker_reject']:.3f} spoof clear={p['spoof_clear']:.3f} "
        f"flag={p['spoof_flag']:.3f} reject_enabled={p['speaker_reject_enabled']} flag_reliable={p['spoof_flag_reliable']} "
        f"clone_resistance_validated={p['clone_resistance_validated']} "
        f"(genuine={m['n_genuine_trials']} impostor={m['n_impostor_trials']} bonafide={m['n_bonafide_clips']} "
        f"clones={m['n_clone_clips']} cleared={m['clones_cleared']} upper95={m['clone_clear_rate_upper95']})"
    )


# ----------------------------------------------------------------------------- main


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--weights", default="models/AASIST.pth")
    ap.add_argument("--cache", type=Path, default=Path("eval_cache"))
    ap.add_argument("--max-trial-s", type=float, default=8.0)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--calibration", type=Path, help="evaluate with this calibration instead of deriving one")
    ap.add_argument("--write-calibration", type=Path, help="write the derived calibration here")
    ap.add_argument("--report", type=Path, default=Path("eval_reports"))
    args = ap.parse_args()

    conditions = args.conditions.split(",")
    for needed in ("clean", "telephone"):
        if needed not in conditions:
            sys.exit(f"condition '{needed}' is required for calibration")

    embedder = ResemblyzerEmbedder()
    detector = AasistDetector(args.weights)
    cache = FeatureCache(args.cache, embedder, detector, args.max_trial_s)

    enroll_files, clips = discover(args.data)
    attack_speakers = {c.speaker for c in clips if c.kind in ("clone", "replay") and c.speaker}
    fold = {c.path: fold_of(c.speaker, attack_speakers, c.path.name) for c in clips}
    enrolled_fold = {s: fold_of(s, attack_speakers) for s in enroll_files}

    # Voiceprints: clean enrollment -> wideband + simulated-telephone narrowband, as the engine does.
    vps, enroll_info = {}, {}
    for spk, files in enroll_files.items():
        wav = np.concatenate([load(f) for f in files])
        emb = embedder.embed(wav, SR)
        vps[spk] = {"wide": emb.vector, "narrow": embedder.embed(telephone(wav), SR).vector}
        enroll_info[spk] = {"speech_s": emb.speech_seconds, "spoof": detector.score(wav).probability}

    # Features for every clip x condition.
    feats: dict[tuple[str, Path], dict] = {}
    t0 = time.time()
    total = len(clips) * len(conditions)
    for ci, cond in enumerate(conditions):
        for k, c in enumerate(clips):
            feats[(cond, c.path)] = cache.get(c.path, cond)
            done = ci * len(clips) + k + 1
            if done % 100 == 0:
                print(f"  features {done}/{total} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)

    def bonafide_feats(cond, speakers_fold):
        return [feats[(cond, c.path)] for c in clips if c.kind == "bonafide" and fold[c.path] == speakers_fold]

    def speaker_scores(cond, speakers_fold, which):
        gen, imp = [], []
        for c in clips:
            if c.kind != "bonafide" or fold[c.path] != speakers_fold:
                continue
            e = np.array(feats[(cond, c.path)]["emb"])
            for spk, vp in vps.items():
                if enrolled_fold[spk] != speakers_fold:
                    continue
                (gen if spk == c.speaker else imp).append(cosine(e, vp[which]))
        return gen, imp

    def clone_spoofs(cond):
        return [feats[(cond, c.path)]["spoof"] for c in clips if c.kind == "clone"]

    def pooled(profile, q_thresholds):
        which = "wide" if profile == "wideband" else "narrow"
        gen, imp, bona, clones, used = [], [], [], [], set()
        for cond in conditions:
            for c in clips:
                feat = feats[(cond, c.path)]
                q = quality_of(feat, q_thresholds, TARGETS["min_speech_s"])
                if q.channel != profile or q.level == "poor":
                    continue
                if c.kind == "clone":  # attack clips: measurement only, any fold
                    clones.append(feat["spoof"])
                    used.add(cond)
                    continue
                if c.kind != "bonafide" or fold[c.path] != "calib":
                    continue
                used.add(cond)
                bona.append(feat["spoof"])
                e = np.array(feat["emb"])
                for spk, vp in vps.items():
                    if enrolled_fold[spk] == "calib":
                        (gen if spk == c.speaker else imp).append(cosine(e, vp[which]))
        return gen, imp, bona, clones, sorted(used)

    data = {"bonafide_feats": bonafide_feats, "speaker_scores": speaker_scores, "pooled": pooled}
    lines: list[str] = []
    out = lines.append

    if args.calibration:
        calib = Calibration.load(args.calibration)
        notes = [f"using existing calibration {args.calibration} ({calib.version})"]
    else:
        raw, notes = derive_calibration(data, "calib", clone_spoofs, conditions)
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        n_spk = Counter(fold_of(s, attack_speakers) for s in {c.speaker for c in clips if c.speaker})
        raw = {
            "version": datetime.now(timezone.utc).strftime("%Y%m%d") + f"-{commit or 'nogit'}",
            "status": "provisional",
            **raw,
            "provenance": {
                "generated_by": "scripts/eval_matching.py",
                "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "git_commit": commit,
                "data": json.loads((args.data / "SOURCES.json").read_text()) if (args.data / "SOURCES.json").exists() else None,
                "fold": "calibration fold (hash of speaker id); attack speakers held out",
                "speakers_per_fold": dict(n_spk),
                "max_trial_s": args.max_trial_s,
                "targets": TARGETS,
                "models": {"speaker": embedder.name, "antispoof": detector.name},
                "status_reason": (
                    "Derived from clean read audiobook speech (LibriSpeech) with simulated channels, "
                    "not from real family phone calls. Treat as provisional until recalibrated on "
                    "representative, consented recordings."
                ),
            },
        }
        calib = Calibration(raw["version"], raw["status"], raw["quality"],
                            {k: Profile(**v) for k, v in raw["profiles"].items()}, raw["provenance"])
        if args.write_calibration:
            args.write_calibration.write_text(json.dumps(raw, indent=2) + "\n")
            notes.append(f"wrote {args.write_calibration}")

    out("# Kinvox evaluation report\n")
    out(f"- generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    out(f"- models: speaker `{embedder.name}`, anti-spoof `{detector.name}`")
    out(f"- calibration `{calib.version}` ({calib.status})")
    out(f"- trials cropped to {args.max_trial_s}s; enrollment always clean")
    n_by = Counter((c.kind, fold[c.path]) for c in clips)
    out(f"- clips: {dict(n_by)}; enrolled speakers: {dict(Counter(enrolled_fold.values()))}")
    out(f"- enrollment spoof scores (clean, genuine): " + ", ".join(f"{s}={v['spoof']:.2f}" for s, v in enroll_info.items()))
    out("\n## Calibration derivation (calibration fold)\n")
    out("```")
    lines.extend(notes)
    out("```")

    # ---- held-out evaluation --------------------------------------------------
    def comparison(feat, q: AudioQuality, spk: str):
        e = np.array(feat["emb"])
        if q.channel == "narrowband":
            return cosine(e, vps[spk]["narrow"]), "narrowband"
        if q.channel == "wideband":
            return cosine(e, vps[spk]["wide"]), "wideband"
        return None, None

    out("\n## Held-out results\n")
    out("Categories: A genuine target, B genuine other person, C clone of target, D synthetic other voice, R replay of target.\n")
    summary = {}
    for cond in conditions:
        spk_gen, spk_imp, clone_scores = [], [], []
        spk_gen_acc = spk_imp_acc = clone_acc = 0
        bona_sp, clone_sp, synth_sp = [], [], []
        naive_gen, naive_imp = [], []
        outcomes: dict[str, Counter] = defaultdict(Counter)
        outcomes_hyp: dict[str, Counter] = defaultdict(Counter)
        channels = Counter()
        profile_used = Counter()
        for c in clips:
            if fold[c.path] != "eval":
                continue
            feat = feats[(cond, c.path)]
            q = quality_of(feat, calib.quality, TARGETS["min_speech_s"])
            channels[(c.kind, q.channel)] += 1
            {"bonafide": bona_sp, "replay": bona_sp, "clone": clone_sp, "synthetic": synth_sp}[c.kind].append(feat["spoof"])
            spoof = SpoofResult(available=True, probability=feat["spoof"], max_window=feat["spoof_max"], windows=feat["windows"])
            for spk in vps:
                if enrolled_fold[spk] != "eval":
                    continue
                score, prof_name = comparison(feat, q, spk)
                profile = calib.profiles.get(prof_name) if prof_name else None
                is_target = c.speaker == spk
                cat = {"bonafide": "A" if is_target else "B", "clone": "C" if is_target else "D",
                       "synthetic": "D", "replay": "R" if is_target else "B"}[c.kind]
                d = decide(q, profile, score, spoof, calib.status)
                outcomes[cat][d.outcome] += 1
                # What would happen if clone resistance were (wrongly) assumed validated.
                hyp = replace(profile, clone_resistance_validated=True) if profile else None
                outcomes_hyp[cat][decide(q, hyp, score, spoof, calib.status).outcome] += 1
                if q.channel == "narrowband" and c.kind == "bonafide":
                    # Naive strategy: phone clip vs the full-band voiceprint and full-band threshold.
                    ns = cosine(np.array(feat["emb"]), vps[spk]["wide"])
                    (naive_gen if is_target else naive_imp).append(ns)
                if score is not None and profile is not None:
                    profile_used[prof_name] += 1
                    passed = score >= profile.speaker_accept
                    if cat == "A":
                        spk_gen.append(score)
                        spk_gen_acc += passed
                    elif cat == "B" and c.kind == "bonafide":
                        spk_imp.append(score)
                        spk_imp_acc += passed
                    elif cat == "C":
                        clone_scores.append(score)
                        clone_acc += passed

        # Spoof thresholds of the profile most clips on this condition were routed to.
        main_prof = calib.profiles[profile_used.most_common(1)[0][0]] if profile_used else calib.profiles["wideband"]
        b, s, cl, sy = np.array(bona_sp), np.array(clone_sp + synth_sp), np.array(clone_sp), np.array(synth_sp)
        s_eer, _ = eer(s, b)
        c_eer, _ = eer(cl, b)
        sp_eer, _ = eer(spk_gen, spk_imp)
        row = {
            "profile": profile_used.most_common(1)[0][0] if profile_used else None,
            "channels": {f"{k}:{ch}": n for (k, ch), n in sorted(channels.items())},
            "speaker": {
                "n_genuine": len(spk_gen), "n_impostor": len(spk_imp), "eer": sp_eer,
                "frr": 1 - spk_gen_acc / len(spk_gen) if spk_gen else float("nan"),
                "far": spk_imp_acc / len(spk_imp) if spk_imp else float("nan"),
                "n_clone": len(clone_scores), "clone_pass": clone_acc,
                "genuine_mean": float(np.mean(spk_gen)) if spk_gen else None,
                "clone_mean": float(np.mean(clone_scores)) if clone_scores else None,
            },
            "spoof": {
                "n_bonafide": len(b), "n_spoof": len(s), "eer": s_eer, "n_clone": len(cl), "eer_clone_only": c_eer,
                "clone_cleared": int(np.sum(cl < main_prof.spoof_clear)), "clone_flagged": int(np.sum(cl >= main_prof.spoof_flag)),
                "synthetic_cleared": int(np.sum(sy < main_prof.spoof_clear)), "n_synthetic": len(sy),
                "bonafide_median": float(np.median(b)) if len(b) else None,
                "bpcer_flag": float(np.mean(b >= main_prof.spoof_flag)) if len(b) else float("nan"),
                "bpcer_not_cleared": float(np.mean(b >= main_prof.spoof_clear)) if len(b) else float("nan"),
                "apcer_cleared": float(np.mean(s < main_prof.spoof_clear)) if len(s) else float("nan"),
                "apcer_not_flagged": float(np.mean(s < main_prof.spoof_flag)) if len(s) else float("nan"),
                "flag_reliable": main_prof.spoof_flag_reliable,
                "clone_resistance_validated": main_prof.clone_resistance_validated,
            },
            "combined": {cat: dict(cnt) for cat, cnt in sorted(outcomes.items())},
            "combined_if_clone_resistance_assumed": {cat: dict(cnt) for cat, cnt in sorted(outcomes_hyp.items())},
        }
        if naive_gen:
            wb = calib.profiles["wideband"]
            ne, _ = eer(naive_gen, naive_imp)
            row["naive_channel_strategy"] = {
                "eer": ne,
                "frr_at_wideband_accept": float(np.mean(np.array(naive_gen) < wb.speaker_accept)),
                "far_at_wideband_accept": float(np.mean(np.array(naive_imp) >= wb.speaker_accept)),
            }
        summary[cond] = row

        sp, so = row["speaker"], row["spoof"]
        out(f"### {cond}\n")
        out(f"Channel routing: {row['channels']}; speaker profile mostly `{row['profile']}`\n")
        out("| Speaker verification | value |\n|---|---|")
        out(f"| genuine / impostor trials | {sp['n_genuine']} / {sp['n_impostor']} |")
        out(f"| EER | {pct(sp['eer'])} |")
        out(f"| FRR at accept threshold (A rejected) | {pct(sp['frr'])} |")
        out(f"| FAR at accept threshold (B accepted) | {pct(sp['far'])} |")
        out(f"| clones passing speaker check alone (C) | {sp['clone_pass']}/{sp['n_clone']} |")
        if "naive_channel_strategy" in row:
            nv = row["naive_channel_strategy"]
            out(f"| naive: phone clip vs full-band voiceprint, EER | {pct(nv['eer'])} |")
            out(f"| naive: FRR / FAR at full-band threshold | {pct(nv['frr_at_wideband_accept'])} / {pct(nv['far_at_wideband_accept'])} |")
        out("\n| Spoof detection | value |\n|---|---|")
        out(f"| bona fide / spoof clips | {so['n_bonafide']} / {so['n_spoof']} |")
        out(f"| EER | {pct(so['eer'])} |")
        out(f"| BPCER: genuine flagged as AI | {pct(so['bpcer_flag'])} |")
        out(f"| BPCER: genuine not cleared | {pct(so['bpcer_not_cleared'])} |")
        out(f"| EER, clones of enrolled speaker only (C) | {pct(so['eer_clone_only'])} |")
        out(f"| clones cleared / flagged (C) | {so['clone_cleared']}/{so['n_clone']} cleared, {so['clone_flagged']}/{so['n_clone']} flagged |")
        out(f"| toy synthetic cleared (D) | {so['synthetic_cleared']}/{so['n_synthetic']} |")
        out(f"| APCER: spoof cleared | {pct(so['apcer_cleared'])} |")
        out(f"| APCER: spoof not flagged | {pct(so['apcer_not_flagged'])} |")
        out(f"| may flag 'possible AI' / clone resistance validated | {so['flag_reliable']} / {so['clone_resistance_validated']} |")
        out("\n| Combined | n | likely authentic (95% upper) | could not verify | possible AI | no match | poor audio |")
        out("|---|---|---|---|---|---|---|")
        for cat in ("A", "B", "C", "D", "R"):
            cnt = outcomes.get(cat)
            if not cnt:
                continue
            n = sum(cnt.values())
            acc = cnt.get(LIKELY_AUTHENTIC, 0)
            out(f"| {cat} | {n} | {acc} ({pct(acc / n)}, <= {pct(wilson_upper(acc, n))}) | {cnt.get('could_not_verify', 0)} | "
                f"{cnt.get('possible_ai_voice', 0)} | {cnt.get('no_match', 0)} | {cnt.get('poor_audio', 0)} |")
        if not main_prof.clone_resistance_validated:
            out("\nIf clone resistance were assumed validated (it is not), \"likely authentic\" would be given to:")
            for cat in ("A", "B", "C", "D"):
                cnt = outcomes_hyp.get(cat)
                if cnt:
                    n = sum(cnt.values())
                    acc = cnt.get(LIKELY_AUTHENTIC, 0)
                    out(f"- {cat}: {acc}/{n} ({pct(acc / n)}, 95% upper {pct(wilson_upper(acc, n))})")
        out("")

    missing = []
    if not any(c.kind == "clone" for c in clips):
        missing.append("No category C (clone of enrolled speaker) data: the key attack is unmeasured.")
    if not any(c.kind == "replay" for c in clips):
        missing.append("No replay recordings: replay attacks are unmeasured.")
    out("## Evidence still missing\n")
    for m in missing + [
        "Modern zero-shot neural clones (e.g. XTTS, F5-TTS, commercial cloning services) of enrolled speakers.",
        "Real phone-call recordings (codecs, AGC, packet loss) rather than simulated channels.",
        "Real family speakers (accents, ages, children, elderly voices) and real enrollment conditions.",
    ]:
        out(f"- {m}")

    args.report.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    (args.report / f"report-{stamp}.md").write_text("\n".join(lines) + "\n")
    (args.report / f"report-{stamp}.json").write_text(json.dumps({"calibration": calib.version, "results": summary}, indent=2, default=float))
    print("\n".join(lines))
    print(f"\nreport written to {args.report}/report-{stamp}.md", file=sys.stderr)


if __name__ == "__main__":
    main()
