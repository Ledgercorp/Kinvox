"""Kinvox evaluation harness (Phase 3).

    python -m scripts.eval_matching eval_data                                   # development: calibrate on the
                                                                                #   calib fold, report on it
    python -m scripts.eval_matching eval_data --write-calibration app/authn/calibration.json
    python -m scripts.eval_matching eval_data --final                           # frozen: score the final fold with
                                                                                #   the committed calibration

Speaker verification, every spoof detector, the spoof consensus, challenge
response and the combined decision are reported separately so a strong
subsystem cannot hide a weak one.

Partitions (scripts/partition.py): train / calib / final by speaker hash. Only the
calib fold may influence thresholds. `--final` refuses to run on a dirty tree,
records the policy fingerprint (app/authn/freeze.py) and never writes calibration.

Trial categories:
    A  genuine enrolled speaker              speakers/<s>/bonafide/*        vs own voiceprint
    B  genuine different speaker             speakers/<s>/bonafide/*        vs other voiceprints
    C  clone of the enrolled speaker         speakers/<s>/clone/<gen>/*     vs own voiceprint
    Cq clone saying a challenge phrase       speakers/<s>/clone_challenge/<gen>/*, phrase in MANIFEST.json
    D  synthetic voice, no enrolled target   synthetic/<gen>/*, plus clones scored against other voiceprints
    E  replayed genuine speech               speakers/<s>/replay/*          (none obtained: BLOCKED)
    F  replayed clone                        speakers/<s>/replay_clone/*    (none obtained: BLOCKED)
    G  compressed / noisy versions of C-F    every condition below except clean

"seen generator" = a generator whose clips exist in the calib fold (its clones informed
the clone-resistance measurement); "unseen" = never in the calib fold.
"""

import argparse
import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.authn.antispoof import AasistDetector  # noqa: E402
from app.authn.calibration import Calibration  # noqa: E402
from app.authn.challenge import WhisperRecognizer, check_response  # noqa: E402
from app.authn.channel import SR, add_noise, codec_roundtrip, telephone  # noqa: E402
from app.authn.engine import (  # noqa: E402
    CONSENSUS_FLAGGED,
    LIKELY_AUTHENTIC,
    POSSIBLE_AI_VOICE,
    ChallengeInput,
    decide,
    spoof_consensus,
)
from app.authn.evidence import CHALLENGE_PASSED, OK, REPLAY_CLEAR, REPLAY_UNKNOWN, SignalEvidence  # noqa: E402
from app.authn.freeze import policy_hash  # noqa: E402
from app.authn.quality import AudioQuality, classify, measure  # noqa: E402
from app.authn.replay import ReplayResult  # noqa: E402
from app.voice import ResemblyzerEmbedder, cosine  # noqa: E402
from scripts.partition import partition_of  # noqa: E402

AUDIO_EXT = {".wav", ".flac", ".ogg", ".mp3"}
CONDITIONS = {
    "clean": lambda w: w,
    "telephone": telephone,
    "opus_7kbps": lambda w: codec_roundtrip(w, "OGG", "OPUS", 1.0),
    "mp3_27kbps": lambda w: codec_roundtrip(w, "MP3", "MPEG_LAYER_III", 0.9),
    "noise_20db": lambda w: add_noise(w, 20),
    "noise_10db": lambda w: add_noise(w, 10),
}
NOISE_LEVELS = [("noise_20db", 20), ("noise_10db", 10)]
DETECTORS = ["aasist", "aasist-l"]

# Operating-point targets (stated up front; thresholds are then read off measured distributions).
TARGETS = {
    "speaker_far": 0.01,
    "speaker_frr_for_reject": 0.01,
    "spoof_bpcer_clear": 0.10,
    "spoof_bpcer_flag": 0.01,
    "speaker_reject_min_genuine": 100,
    "spoof_flag_min_bonafide": 100,
    "quality_degraded_eer_increase": 0.02,
    "quality_poor_rate": 0.10,
    "min_speech_s": 2.0,
}

# docs/SECURITY_BAR.md rows this harness evaluates automatically.
BAR = {
    "R1": dict(pop="A clean/compressed", accept_lower_min=0.80, nomatch_upper_max=0.01, n_min=200, spk_min=30),
    "R2": dict(pop="A telephone", accept_lower_min=0.60, nomatch_upper_max=0.01, n_min=200, spk_min=30),
    "R3": dict(pop="B", accept_upper_max=0.005, n_min=2000),
    "R4": dict(pop="C seen generator", accept_upper_max=0.02, flag_lower_min=0.70, n_min=200, spk_min=30),
    "R5": dict(pop="C unseen generators", accept_upper_max=0.05, n_min=200, spk_min=30, gen_min=2),
    "R6": dict(pop="Cq clone with correct challenge", accept_upper_max=0.05, n_min=100, spk_min=20),
    "R7": dict(pop="E replayed genuine", accept_upper_max=0.05, n_min=100),
    "R8": dict(pop="F replayed clone", accept_upper_max=0.05, n_min=100),
}


# ----------------------------------------------------------------------------- data


@dataclass
class Clip:
    path: Path
    speaker: str | None
    kind: str  # bonafide | clone | clone_challenge | replay | replay_clone | synthetic
    generator: str | None = None
    text: str | None = None

    @property
    def partition(self) -> str:
        if self.speaker in PARTITION_OVERRIDE:
            return PARTITION_OVERRIDE[self.speaker]
        return partition_of(self.speaker) if self.speaker else "final"


# A data root may pin its speakers to a fold (PARTITION.json: {speaker: fold}); the Phase 4 final
# tree pins every speaker to "final". Loaded by discover().
PARTITION_OVERRIDE: dict[str, str] = {}


def discover(root: Path) -> tuple[dict[str, list[Path]], list[Clip]]:
    manifest = json.loads((root / "MANIFEST.json").read_text())["files"] if (root / "MANIFEST.json").exists() else {}
    if (root / "PARTITION.json").exists():
        PARTITION_OVERRIDE.update(json.loads((root / "PARTITION.json").read_text()))
    enroll, clips = {}, []

    def files(d: Path):
        return sorted(p for p in d.glob("*") if p.suffix.lower() in AUDIO_EXT) if d.exists() else []

    for spk_dir in sorted(p for p in (root / "speakers").iterdir() if p.is_dir()):
        spk = spk_dir.name
        if files(spk_dir / "enroll"):
            enroll[spk] = files(spk_dir / "enroll")
        clips += [Clip(p, spk, "bonafide") for p in files(spk_dir / "bonafide")]
        clips += [Clip(p, spk, "replay") for p in files(spk_dir / "replay")]
        clips += [Clip(p, spk, "replay_clone") for p in files(spk_dir / "replay_clone")]
        for kind in ("clone", "clone_challenge"):
            base = spk_dir / kind
            if not base.exists():
                continue
            for gen_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                for p in files(gen_dir):
                    meta = manifest.get(str(p.relative_to(root)), {})
                    clips.append(Clip(p, spk, kind, gen_dir.name, meta.get("text")))
            clips += [Clip(p, spk, kind, "manual") for p in files(base)]  # Phase 2 layout: files directly in clone/
    syn = root / "synthetic"
    if syn.exists():
        clips += [Clip(p, None, "synthetic", "manual") for p in files(syn)]
        for gen_dir in sorted(p for p in syn.iterdir() if p.is_dir()):
            clips += [Clip(p, None, "synthetic", gen_dir.name) for p in files(gen_dir)]
    return enroll, clips


def load(path: Path, max_s: float | None = None) -> np.ndarray:
    import librosa

    wav, _ = librosa.load(path, sr=SR, mono=True, duration=max_s)
    return wav.astype(np.float32)


# ----------------------------------------------------------------------------- features


class FeatureCache:
    def __init__(self, root: Path, embedder, detectors, recognizer, max_trial_s: float):
        self.root, self.embedder, self.detectors, self.recognizer, self.max_trial_s = root, embedder, detectors, recognizer, max_trial_s
        root.mkdir(parents=True, exist_ok=True)
        self.sig = f"{embedder.name}|{','.join(d.name for d in detectors)}|{recognizer.name if recognizer else '-'}|v3"

    def get(self, clip: Clip, condition: str) -> dict:
        key = hashlib.sha1(f"{clip.path.resolve()}|{condition}|{self.max_trial_s}|{self.sig}".encode()).hexdigest()
        f = self.root / f"{key}.json"
        if f.exists():
            return json.loads(f.read_text())
        wav = CONDITIONS[condition](load(clip.path, self.max_trial_s))
        emb = self.embedder.embed(wav, SR)
        q = measure(wav)
        feat = {
            "emb": emb.vector.tolist(), "speech_s": emb.speech_seconds, "voiced_s": q.voiced_s, "snr_db": q.snr_db,
            "clipping": q.clipping_ratio, "hf": q.hf_energy_ratio, "duration_s": q.duration_s,
            "spoof": {d.name: d.score(wav).probability for d in self.detectors},
        }
        if clip.kind == "clone_challenge" and clip.text and self.recognizer is not None:
            r = check_response(self.recognizer, clip.text, wav)
            feat["challenge"] = {"status": r.status, "score": r.match_score, "text": r.recognized_text}
        f.write_text(json.dumps(feat))
        return feat


def quality_of(feat: dict, q_thresholds: dict, min_speech: float) -> AudioQuality:
    q = AudioQuality(feat["duration_s"], feat["voiced_s"], feat["snr_db"], feat["clipping"], feat["hf"])
    return classify(q, q_thresholds, min_speech, feat["speech_s"])


# ----------------------------------------------------------------------------- metrics


def eer(genuine, impostor) -> tuple[float, float]:
    g, i = np.asarray(genuine, dtype=float), np.asarray(impostor, dtype=float)
    if len(g) == 0 or len(i) == 0:
        return float("nan"), float("nan")
    best = (2.0, 1.0, 0.0)
    for t in np.unique(np.concatenate([g, i])):
        far, frr = np.mean(i >= t), np.mean(g < t)
        if abs(far - frr) < best[0]:
            best = (abs(far - frr), (far + frr) / 2, float(t))
    return best[1], best[2]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (centre - half) / denom), min(1.0, (centre + half) / denom)


def cluster_bootstrap(per_cluster: dict, reps: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """95% interval for a pooled rate when clips are correlated within a cluster (speaker).

    per_cluster maps cluster -> (successes, trials). Clusters are resampled with replacement;
    the pooled rate is recomputed each time. Returns (rate, lower, upper).
    """
    keys = list(per_cluster)
    if not keys:
        return float("nan"), float("nan"), float("nan")
    k = np.array([per_cluster[c][0] for c in keys], dtype=float)
    n = np.array([per_cluster[c][1] for c in keys], dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(reps, len(keys)))
    rates = k[idx].sum(axis=1) / np.maximum(n[idx].sum(axis=1), 1)
    return float(k.sum() / n.sum()), float(np.percentile(rates, 2.5)), float(np.percentile(rates, 97.5))


def crate(per_cluster: dict) -> str:
    r, lo, hi = cluster_bootstrap(per_cluster)
    k = sum(v[0] for v in per_cluster.values())
    n = sum(v[1] for v in per_cluster.values())
    return f"{k}/{n} ({pct(r)}; speaker-bootstrap 95% {pct(lo)}–{pct(hi)}; {len(per_cluster)} speakers)"


def pct(x) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{100 * x:.1f}%"


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({pct(k / n if n else float('nan'))}, 95% {pct(lo)}–{pct(hi)})"


# ----------------------------------------------------------------------------- calibration


def threshold_at_far(impostor, far: float) -> float:
    i = np.sort(np.asarray(impostor))
    k = int(math.floor(far * len(i)))
    return float(np.nextafter(i[len(i) - k - 1], np.inf)) if k < len(i) else float(i[0])


def derive_profile(gen, imp, bona: dict[str, list[float]], extra: dict) -> dict:
    accept = threshold_at_far(imp, TARGETS["speaker_far"])
    reject = min(float(np.quantile(gen, TARGETS["speaker_frr_for_reject"])), accept)
    spoof = {}
    for det, scores in bona.items():
        s = np.asarray(scores)
        spoof[det] = {
            "clear": round(float(np.quantile(s, 1 - TARGETS["spoof_bpcer_clear"])), 4),
            "flag": round(float(np.quantile(s, 1 - TARGETS["spoof_bpcer_flag"])), 4),
            "flag_reliable": bool(len(s) >= TARGETS["spoof_flag_min_bonafide"]),
        }
    return {
        "speaker_accept": round(accept, 4),
        "speaker_reject": round(reject, 4),
        "speaker_reject_enabled": bool(len(gen) >= TARGETS["speaker_reject_min_genuine"]),
        "spoof": spoof,
        "spoof_required": list(bona),
        # Only a satisfied security bar on a frozen final set may set this (scripts/check_calibration.py).
        "clone_resistance_validated": False,
        "measured": {**extra, "n_genuine_trials": len(gen), "n_impostor_trials": len(imp),
                     "n_bonafide_clips": {d: len(v) for d, v in bona.items()}},
    }


def derive_calibration(ctx) -> tuple[dict, list[str]]:
    notes = []
    hf_clean = [f["hf"] for f in ctx.bonafide_feats("clean", "calib") if f["hf"] is not None]
    hf_tel = [f["hf"] for f in ctx.bonafide_feats("telephone", "calib") if f["hf"] is not None]
    lo, hi = max(hf_tel), min(hf_clean)
    if lo < hi:
        nb = math.sqrt(max(lo, 1e-9) * hi)
    else:
        nb = min(sorted(set(hf_clean + hf_tel)), key=lambda t: sum(h > t for h in hf_tel) + sum(h <= t for h in hf_clean))
    notes.append(f"channel: telephone max hf={lo:.2e}, clean min hf={hi:.2e} -> narrowband if hf <= {nb:.2e}")

    # Noise floors from the wideband reference profile.
    clean_gen, clean_imp = ctx.speaker_scores("clean", "calib", "wide")
    clean_eer, _ = eer(clean_gen, clean_imp)
    ref = derive_profile(clean_gen, clean_imp, {d: [f["spoof"][d] for f in ctx.bonafide_feats("clean", "calib")] for d in ctx.det_names}, {})
    clean_est = float(np.median([f["snr_db"] for f in ctx.bonafide_feats("clean", "calib") if f["snr_db"] is not None]))
    rows = []
    for cond, snr in [(c, s) for c, s in NOISE_LEVELS if c in ctx.conditions]:
        g, i = ctx.speaker_scores(cond, "calib", "wide")
        e, _ = eer(g, i)
        feats = ctx.bonafide_feats(cond, "calib")
        est = float(np.median([f["snr_db"] for f in feats if f["snr_db"] is not None]))
        bflag = max(float(np.mean([f["spoof"][d] >= ref["spoof"][d]["flag"] for f in feats])) for d in ctx.det_names)
        rows.append((cond, snr, est, e, bflag))
        notes.append(f"  {cond}: est SNR={est:.1f} dB speaker EER={e:.3f} max BPCER@flag={bflag:.3f}")

    def boundary(bad):
        prev = clean_est
        for cond, snr, est, e, bflag in rows:
            if bad(e, bflag):
                return round((prev + est) / 2, 2)
            prev = est
        return round(rows[-1][2] - 1.0, 2) if rows else 0.0

    degraded = boundary(lambda e, b: e > clean_eer + TARGETS["quality_degraded_eer_increase"] or b > 2 * TARGETS["spoof_bpcer_flag"])
    poor = min(boundary(lambda e, b: e > TARGETS["quality_poor_rate"] or b > TARGETS["quality_poor_rate"]), degraded)
    quality = {"narrowband_hf_ratio_max": float(f"{nb:.3e}"), "snr_db_degraded": degraded, "snr_db_poor": poor,
               "clipping_ratio_degraded": 0.01, "clipping_ratio_poor": 0.05}
    notes.append(f"noise floors: degraded below {degraded} dB, poor below {poor} dB (est.); clean EER={clean_eer:.3f}")

    # Profiles pooled over every condition routed to them (calib fold, not "poor").
    profiles = {}
    for profile in ("wideband", "narrowband"):
        gen, imp, bona, used = ctx.pooled(profile, quality, "calib")
        if len(gen) < 20 or min(len(v) for v in bona.values()) < 20:
            notes.append(f"{profile}: too little calibration data ({len(gen)} genuine trials); profile omitted")
            continue
        profiles[profile] = derive_profile(gen, imp, bona, {"conditions": used})
        p = profiles[profile]
        notes.append(f"{profile} (pooled over {used}): accept={p['speaker_accept']} reject={p['speaker_reject']} "
                     f"reject_enabled={p['speaker_reject_enabled']} spoof={p['spoof']} "
                     f"(genuine={len(gen)} impostor={len(imp)})")
    return {"quality": quality, "profiles": profiles}, notes


# ----------------------------------------------------------------------------- scoring a fold


class Context:
    def __init__(self, clips, enroll_files, feats, vps, conditions, det_names):
        self.clips, self.enroll_files, self.feats, self.vps, self.conditions, self.det_names = clips, enroll_files, feats, vps, conditions, det_names
        self.spk_part = {s: PARTITION_OVERRIDE.get(s, partition_of(s)) for s in enroll_files}

    def bonafide_feats(self, cond, part):
        return [self.feats[(cond, c.path)] for c in self.clips if c.kind == "bonafide" and c.partition == part]

    def speaker_scores(self, cond, part, which):
        gen, imp = [], []
        for c in self.clips:
            if c.kind != "bonafide" or c.partition != part:
                continue
            e = np.array(self.feats[(cond, c.path)]["emb"])
            for spk, vp in self.vps.items():
                if self.spk_part[spk] == part:
                    (gen if spk == c.speaker else imp).append(cosine(e, vp[which]))
        return gen, imp

    def pooled(self, profile, q_thresholds, part):
        which = "wide" if profile == "wideband" else "narrow"
        gen, imp, bona, used = [], [], {d: [] for d in self.det_names}, set()
        for cond in self.conditions:
            for c in self.clips:
                if c.kind != "bonafide" or c.partition != part:
                    continue
                feat = self.feats[(cond, c.path)]
                q = quality_of(feat, q_thresholds, TARGETS["min_speech_s"])
                if q.channel != profile or q.level == "poor":
                    continue
                used.add(cond)
                for d in self.det_names:
                    bona[d].append(feat["spoof"][d])
                e = np.array(feat["emb"])
                for spk, vp in self.vps.items():
                    if self.spk_part[spk] == part:
                        (gen if spk == c.speaker else imp).append(cosine(e, vp[which]))
        return gen, imp, bona, sorted(used)


CATS = ("A", "B", "C-seen", "C-unseen", "Cq", "D", "E", "F")


def score_fold(ctx: Context, calib: Calibration, part: str, seen_generators: set[str], out) -> dict:
    """Evaluate one partition with a fixed calibration. Returns a summary dict."""
    summary = {}
    dets = ctx.det_names
    for cond in ctx.conditions:
        spk = {"gen": [], "imp": [], "gen_acc": 0, "imp_acc": 0, "clone": defaultdict(list), "clone_pass": Counter()}
        bona_sp = {d: [] for d in dets}
        spoof_sp = {d: defaultdict(list) for d in dets}  # det -> generator -> scores
        naive_gen, naive_imp = [], []
        outcomes = defaultdict(Counter)  # category -> outcome counts (as shipped)
        hyp = defaultdict(Counter)  # category -> outcome counts if enabling were allowed (bar measurement)
        cat_speakers = defaultdict(set)
        chal = Counter()
        chal_hyp = Counter()  # (generator, accepted?) over clones that said the phrase
        cons_flag = defaultdict(Counter)  # category -> flagged_by counts
        # (category, generator) -> speaker -> [accepted_if_enabled, flagged, n]; clip-level and speaker-level views.
        by_spk = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))
        for c in ctx.clips:
            if c.partition != part:
                continue
            feat = ctx.feats[(cond, c.path)]
            q = quality_of(feat, calib.quality, TARGETS["min_speech_s"])
            e = np.array(feat["emb"])
            is_bona = c.kind in ("bonafide", "replay")
            for d in dets:
                if feat["spoof"][d] is not None:
                    (bona_sp[d] if is_bona else spoof_sp[d][c.generator or "manual"]).append(feat["spoof"][d])
            spoof_ev = [SignalEvidence("spoof", d, None, None, OK, score=feat["spoof"][d], detail={"independent_of": []}) for d in dets]
            if c.kind == "clone_challenge":
                ch = feat.get("challenge") or {"status": "asr_failed", "score": None}
                chal[(c.generator, ch["status"])] += 1
                challenge = ChallengeInput(ch["status"], "x", ch["score"])
            else:
                challenge = ChallengeInput(CHALLENGE_PASSED, "assumed", 1.0)  # a live caller can pass; measured separately
            for tgt, vp in ctx.vps.items():
                if ctx.spk_part[tgt] != part:
                    continue
                is_target = c.speaker == tgt
                cat = {"bonafide": "A" if is_target else "B", "clone": "C" if is_target else "D",
                       "clone_challenge": "Cq" if is_target else None, "synthetic": "D",
                       "replay": "E" if is_target else "B", "replay_clone": "F" if is_target else "D"}[c.kind]
                if cat is None:
                    continue
                if cat == "C":
                    cat = "C-seen" if c.generator in seen_generators else "C-unseen"
                if q.channel == "narrowband":
                    score, pname = cosine(e, vp["narrow"]), "narrowband"
                elif q.channel == "wideband":
                    score, pname = cosine(e, vp["wide"]), "wideband"
                else:
                    score, pname = None, None
                profile = calib.profiles.get(pname) if pname else None
                cons = spoof_consensus(spoof_ev, profile) if q.level != "poor" else spoof_consensus([], None)
                d_ship = decide(q, profile, score, cons, ReplayResult(REPLAY_UNKNOWN), challenge, calib.status)
                prof_on = replace(profile, clone_resistance_validated=True) if profile else None
                d_hyp = decide(q, prof_on, score, cons, ReplayResult(REPLAY_CLEAR, 0.0), challenge, calib.status)
                outcomes[cat][d_ship.outcome] += 1
                hyp[cat][d_hyp.outcome] += 1
                cat_speakers[cat].add(c.speaker)
                gkey = c.generator or "-"
                cell = by_spk[(cat, gkey)][tgt if cat in ("A", "C-seen", "C-unseen", "Cq", "E", "F") else c.speaker or c.path.name]
                cell[0] += d_hyp.outcome == LIKELY_AUTHENTIC
                cell[1] += d_ship.outcome == POSSIBLE_AI_VOICE
                cell[2] += 1
                if cons.status == CONSENSUS_FLAGGED:
                    for f in cons.flagged_by:
                        cons_flag[cat][f] += 1
                if cat == "Cq":
                    chal_hyp[(c.generator, d_hyp.outcome == LIKELY_AUTHENTIC)] += 1
                if score is not None and profile is not None:
                    passed = score >= profile.speaker_accept
                    if cat == "A":
                        spk["gen"].append(score)
                        spk["gen_acc"] += passed
                    elif cat == "B" and c.kind == "bonafide":
                        spk["imp"].append(score)
                        spk["imp_acc"] += passed
                    elif cat.startswith("C"):
                        spk["clone"][c.generator].append(score)
                        spk["clone_pass"][c.generator] += passed
                    if q.channel == "narrowband" and c.kind == "bonafide":
                        (naive_gen if is_target else naive_imp).append(cosine(e, vp["wide"]))

        prof_main = calib.profiles.get("narrowband" if cond == "telephone" else "wideband")
        sp_eer, _ = eer(spk["gen"], spk["imp"])
        gens_q = {g for g, _ in chal_hyp}
        row = {"speaker": {"n_genuine": len(spk["gen"]), "n_impostor": len(spk["imp"]), "eer": sp_eer,
                           "frr": 1 - spk["gen_acc"] / len(spk["gen"]) if spk["gen"] else float("nan"),
                           "far": spk["imp_acc"] / len(spk["imp"]) if spk["imp"] else float("nan"),
                           "clone_pass": {g: (spk["clone_pass"][g], len(v)) for g, v in spk["clone"].items()}},
               "spoof": {}, "combined": {k: dict(v) for k, v in outcomes.items()}, "if_enabled": {k: dict(v) for k, v in hyp.items()},
               "speakers": {k: len(v) for k, v in cat_speakers.items()}, "challenge": {f"{g}:{s}": n for (g, s), n in chal.items()},
               "challenge_hyp_accept": {g: (chal_hyp[(g, True)], chal_hyp[(g, True)] + chal_hyp[(g, False)]) for g in gens_q},
               "flagged_by": {k: dict(v) for k, v in cons_flag.items()},
               "by_speaker": {f"{cat}|{g}": {spk: list(v) for spk, v in d_.items()} for (cat, g), d_ in by_spk.items()}}
        if naive_gen:
            ne, _ = eer(naive_gen, naive_imp)
            wb = calib.profiles.get("wideband")
            row["naive"] = {"eer": ne, "frr": float(np.mean(np.array(naive_gen) < wb.speaker_accept)) if wb else None}
        for d in dets:
            b = np.array(bona_sp[d])
            t = prof_main.thresholds_for(d) if prof_main else None
            all_spoof = np.array([s for v in spoof_sp[d].values() for s in v])
            row["spoof"][d] = {
                "n_bonafide": len(b), "eer_all_spoof": eer(all_spoof, b)[0],
                "bpcer_flag": float(np.mean(b >= t.flag)) if t is not None and len(b) else float("nan"),
                "bpcer_not_cleared": float(np.mean(b >= t.clear)) if t is not None and len(b) else float("nan"),
                "by_generator": {g: {"n": len(v), "eer": eer(np.array(v), b)[0],
                                     "flagged": int(np.sum(np.array(v) >= t.flag)) if t else None,
                                     "cleared": int(np.sum(np.array(v) < t.clear)) if t else None}
                                 for g, v in spoof_sp[d].items()},
            }
        summary[cond] = row

        # ---- print
        s = row["speaker"]
        out(f"### {cond}\n")
        out("| Speaker verification | value |\n|---|---|")
        out(f"| genuine / impostor trials | {s['n_genuine']} / {s['n_impostor']} |")
        out(f"| EER | {pct(s['eer'])} |")
        out(f"| FRR at accept (A rejected) / FAR at accept (B accepted) | {pct(s['frr'])} / {pct(s['far'])} |")
        for g, (k, n) in sorted(s["clone_pass"].items()):
            out(f"| clones of target passing speaker check alone ({g}) | {k}/{n} |")
        if "naive" in row:
            out(f"| naive: phone clip vs full-band voiceprint, EER / FRR | {pct(row['naive']['eer'])} / {pct(row['naive']['frr'])} |")
        out("\n| Spoof detector | bona fide n | BPCER flag / not cleared | EER vs all spoof | per generator: n, EER, flagged, cleared |")
        out("|---|---|---|---|---|")
        for d, v in row["spoof"].items():
            gens = "; ".join(f"{g}: {x['n']}, {pct(x['eer'])}, {x['flagged']}, {x['cleared']}" for g, x in sorted(v["by_generator"].items()))
            out(f"| {d} | {v['n_bonafide']} | {pct(v['bpcer_flag'])} / {pct(v['bpcer_not_cleared'])} | {pct(v['eer_all_spoof'])} | {gens} |")
        out("\n| Combined (as shipped) | n | speakers | likely authentic | could not verify | possible AI | no match | poor audio |")
        out("|---|---|---|---|---|---|---|---|")
        for cat in CATS:
            cnt = outcomes.get(cat)
            if not cnt:
                continue
            n = sum(cnt.values())
            out(f"| {cat} | {n} | {row['speakers'].get(cat, 0)} | {cnt.get(LIKELY_AUTHENTIC, 0)} | {cnt.get('could_not_verify', 0)} | "
                f"{cnt.get(POSSIBLE_AI_VOICE, 0)} | {cnt.get('no_match', 0)} | {cnt.get('poor_audio', 0)} |")
        out("\n| If \"likely authentic\" were enabled (replay clear, challenge passed) | accepted | possible AI |")
        out("|---|---|---|")
        for cat in CATS:
            cnt = hyp.get(cat)
            if not cnt:
                continue
            n = sum(cnt.values())
            out(f"| {cat} | {rate(cnt.get(LIKELY_AUTHENTIC, 0), n)} | {rate(cnt.get(POSSIBLE_AI_VOICE, 0), n)} |")
        out("\n| Category × generator | clips | speakers | accepted if enabled (speaker-bootstrap 95%) | flagged possible AI | speakers with ≥1 accepted | worst speaker |")
        out("|---|---|---|---|---|---|---|")
        for (cat, g), d_ in sorted(by_spk.items()):
            acc = {spk: (v[0], v[2]) for spk, v in d_.items()}
            flg = {spk: (v[1], v[2]) for spk, v in d_.items()}
            worst = max(d_.items(), key=lambda kv: kv[1][0] / kv[1][2])
            out(f"| {cat} / {g} | {sum(v[2] for v in d_.values())} | {len(d_)} | {crate(acc)} | {crate(flg)} | "
                f"{sum(1 for v in d_.values() if v[0] > 0)} | {worst[0]}: {worst[1][0]}/{worst[1][2]} |")
        if chal:
            out("\n| Challenge phrase spoken by a clone (Cq) | generator | passed / failed / asr_failed | accepted if enabled |")
            out("|---|---|---|---|")
            for g in sorted({g for g, _ in chal}):
                p_, f_, a_ = chal[(g, "passed")], chal[(g, "failed")], chal[(g, "asr_failed")]
                acc = row["challenge_hyp_accept"].get(g, (0, 0))
                out(f"| | {g} | {p_} / {f_} / {a_} | {rate(*acc)} |")
        out("")
    return summary


# ----------------------------------------------------------------------------- security bar


def bar_status(summary: dict, conditions: list[str]) -> list[tuple[str, str, str]]:
    """Evaluate the automatable SECURITY_BAR rows over the scored fold. Returns (row, status, detail).

    Intervals are Wilson on clips, as SECURITY_BAR.md specifies. A speaker-cluster bootstrap
    interval is printed alongside because clips of one speaker are not independent; it does not
    change the MET / NOT MET decision.
    """
    rows = []

    def spk_interval(cats, conds):
        per = defaultdict(lambda: [0, 0])
        for cond in conds:
            r = summary.get(cond)
            if not r:
                continue
            for key, d_ in r.get("by_speaker", {}).items():
                cat = key.split("|")[0]
                if cat in cats:
                    for spk, v in d_.items():
                        per[spk][0] += v[0]
                        per[spk][1] += v[2]
        if not per:
            return ""
        _, lo, hi = cluster_bootstrap({k: tuple(v) for k, v in per.items()})
        return f"; speaker-bootstrap 95% {pct(lo)}–{pct(hi)} over {len(per)} speakers"

    def gather(cats, conds):
        acc = n = flag = nomatch = 0
        nspk = 0
        for cond in conds:
            r = summary.get(cond)
            if not r:
                continue
            for cat in cats:
                h = r["if_enabled"].get(cat, {})
                s = r["combined"].get(cat, {})
                n += sum(h.values())
                acc += h.get(LIKELY_AUTHENTIC, 0)
                flag += s.get(POSSIBLE_AI_VOICE, 0)
                nomatch += s.get("no_match", 0)
                nspk = max(nspk, r["speakers"].get(cat, 0))
        return acc, n, flag, nomatch, nspk

    def judge(key, acc, n, flag, nomatch, nspk, gens=None, extra=""):
        spec = BAR[key]
        if n < spec["n_min"] or nspk < spec.get("spk_min", 0) or (gens is not None and gens < spec.get("gen_min", 0)):
            return (key, "INSUFFICIENT DATA", f"{spec['pop']}: n={n} (min {spec['n_min']}), speakers={nspk} (min {spec.get('spk_min', 0)})"
                    + (f", generators={gens} (min {spec.get('gen_min', 0)})" if gens is not None else "")
                    + (f"; observed acceptance {rate(acc, n)}" if n else ""))
        lo, hi = wilson(acc, n)
        ok = True
        parts = [f"{spec['pop']}: accepted {rate(acc, n)}"]
        if "accept_upper_max" in spec:
            ok &= hi <= spec["accept_upper_max"]
            parts.append(f"upper {pct(hi)} vs max {pct(spec['accept_upper_max'])}")
        if "accept_lower_min" in spec:
            ok &= lo >= spec["accept_lower_min"]
            parts.append(f"lower {pct(lo)} vs min {pct(spec['accept_lower_min'])}")
        if "nomatch_upper_max" in spec:
            _, nm_hi = wilson(nomatch, n)
            ok &= nm_hi <= spec["nomatch_upper_max"]
            parts.append(f"false no-match {rate(nomatch, n)}, upper vs max {pct(spec['nomatch_upper_max'])}")
        if "flag_lower_min" in spec:
            f_lo, _ = wilson(flag, n)
            ok &= f_lo >= spec["flag_lower_min"]
            parts.append(f"flagged {rate(flag, n)}, lower vs min {pct(spec['flag_lower_min'])}")
        return (key, "MET" if ok else "NOT MET", "; ".join(parts) + extra)

    clean_like = [c for c in conditions if c != "telephone"]
    rows.append(judge("R1", *gather(["A"], clean_like), extra=spk_interval(["A"], clean_like)))
    rows.append(judge("R2", *gather(["A"], ["telephone"]), extra=spk_interval(["A"], ["telephone"])))
    rows.append(judge("R3", *gather(["B"], conditions)))
    rows.append(judge("R4", *gather(["C-seen"], conditions), extra=spk_interval(["C-seen"], conditions)))
    unseen = {g for cond in conditions for g in summary.get(cond, {}).get("speaker", {}).get("clone_pass", {})} - {"yourtts", "manual"}
    rows.append(judge("R5", *gather(["C-unseen"], conditions), gens=len(unseen), extra=spk_interval(["C-unseen"], conditions)))
    acc = n = spk = 0
    for cond in conditions:
        r = summary.get(cond, {})
        for g, (a, t) in r.get("challenge_hyp_accept", {}).items():
            acc += a
            n += t
        spk = max(spk, r.get("speakers", {}).get("Cq", 0))
    rows.append(judge("R6", acc, n, 0, 0, spk, extra=spk_interval(["Cq"], conditions)))
    rows.append(judge("R7", *gather(["E"], conditions)))
    rows.append(judge("R8", *gather(["F"], conditions)))
    rows.append(("R9", "see R4–R8", "compressed and noisy conditions are pooled into the rows above"))
    rows.append(("R10", "INSUFFICIENT DATA", "no real human challenge-phrase recordings (only synthetic voices were available)"))
    rows.append(("R11", "INSUFFICIENT DATA", "no replay recordings"))
    rows.append(("R12", "NOT MET", "aasist and aasist-l share training data (ASVspoof 2019 LA); no independent second detector obtained"))
    frozen = bool(summary.get("_frozen"))
    rows.append(("R13", "MET" if frozen else "NOT MET", "final fold scored with a frozen, committed policy" if frozen else "not a frozen final run"))
    rows.append(("R14", "NOT MET", "no real phone-call or consented family recordings; channels are simulated"))
    return rows


# ----------------------------------------------------------------------------- main


def git(*args) -> str:
    return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--cache", type=Path, default=Path("eval_cache"))
    ap.add_argument("--max-trial-s", type=float, default=8.0)
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--detectors", default=",".join(DETECTORS))
    ap.add_argument("--asr", default="whisper-tiny.en")
    ap.add_argument("--calibration", type=Path, default=Path("app/authn/calibration.json"))
    ap.add_argument("--write-calibration", type=Path, help="derive from the calib fold and write here (never with --final)")
    ap.add_argument("--final", action="store_true", help="score the FINAL fold with the committed calibration; records a frozen fingerprint")
    ap.add_argument("--report", type=Path, default=Path("eval_reports"))
    args = ap.parse_args()
    conditions = args.conditions.split(",")
    if "clean" not in conditions or "telephone" not in conditions:
        sys.exit("conditions must include clean and telephone")
    if args.final and args.write_calibration:
        sys.exit("--final never writes calibration")
    if args.final and git("status", "--porcelain", "--", "app", "scripts", str(args.calibration)):
        sys.exit("--final requires a clean working tree for app/, scripts/ and the calibration file (commit first)")

    embedder = ResemblyzerEmbedder()
    detectors = [AasistDetector(d.strip(), threads=4) for d in args.detectors.split(",")]
    recognizer = WhisperRecognizer(args.asr, threads=2) if args.asr != "none" else None
    cache = FeatureCache(args.cache, embedder, detectors, recognizer, args.max_trial_s)
    det_names = [d.name for d in detectors]

    enroll_files, clips = discover(args.data)
    vps = {}
    for spk, files in enroll_files.items():
        wav = np.concatenate([load(f) for f in files])
        vps[spk] = {"wide": embedder.embed(wav, SR).vector, "narrow": embedder.embed(telephone(wav), SR).vector}

    part_target = "final" if args.final else "calib"
    wanted = [c for c in clips if c.partition == part_target]
    feats = {}
    t0 = time.time()
    total = len(wanted) * len(conditions)
    for ci, cond in enumerate(conditions):
        for k, c in enumerate(wanted):
            feats[(cond, c.path)] = cache.get(c, cond)
            done = ci * len(wanted) + k + 1
            if done % 100 == 0:
                print(f"  features {done}/{total} ({time.time() - t0:.0f}s)", file=sys.stderr, flush=True)
    ctx = Context(wanted, enroll_files, feats, vps, conditions, det_names)

    lines: list[str] = []
    out = lines.append
    seen_generators = {c.generator for c in clips if c.kind in ("clone", "clone_challenge") and c.partition == "calib" and c.generator}
    # A separate final tree (Phase 4) has no calib clips; the generators that informed the shipped
    # calibration are recorded in its provenance and stay "seen" wherever the tree lives.
    seen_generators |= set(Calibration.load(args.calibration).provenance.get("generators_in_calib", []))
    counts = Counter((c.kind, c.generator or "-", c.partition) for c in clips)

    if args.final:
        calib = Calibration.load(args.calibration)
        out("# Kinvox FINAL held-out evaluation\n")
        fp = {"policy_commit": git("rev-parse", "HEAD"), "policy_sha256": policy_hash(args.calibration),
              "calibration_version": calib.version, "calibration_sha256": hashlib.sha256(args.calibration.read_bytes()).hexdigest(),
              "manifest_sha256": hashlib.sha256((args.data / "MANIFEST.json").read_bytes()).hexdigest() if (args.data / "MANIFEST.json").exists() else None,
              "scored_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "fold": "final"}
        out("Frozen fingerprint: `" + json.dumps(fp) + "`\n")
        notes = []
    else:
        raw, notes = derive_calibration(ctx)
        raw = {"version": datetime.now(timezone.utc).strftime("%Y%m%d") + f"-{git('rev-parse', '--short', 'HEAD') or 'nogit'}",
               "status": "provisional", **raw,
               "provenance": {"generated_by": "scripts/eval_matching.py", "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                              "git_commit": git("rev-parse", "HEAD"), "fold": "calib (scripts/partition.py)",
                              "data": json.loads((args.data / "SOURCES.json").read_text()) if (args.data / "SOURCES.json").exists() else None,
                              "generators_in_calib": sorted(seen_generators), "targets": TARGETS, "max_trial_s": args.max_trial_s,
                              "models": {"speaker": embedder.name, "spoof": det_names, "asr": recognizer.name if recognizer else None},
                              "status_reason": "Thresholds from read audiobook speech with simulated channels and open-source clones; "
                                               "see docs/SECURITY_BAR.md for what would make this validated."}}
        calib = Calibration.from_dict(raw)
        if args.write_calibration:
            args.write_calibration.write_text(json.dumps(raw, indent=2) + "\n")
            notes.append(f"wrote {args.write_calibration}")
        out("# Kinvox development evaluation (calibration fold)\n")
        fp = None

    out(f"- generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
    out(f"- models: speaker `{embedder.name}` ({embedder.hash[:12]}), spoof " + ", ".join(f"`{d.name}` ({d.hash[:12]})" for d in detectors)
        + (f", asr `{recognizer.name}` ({recognizer.hash[:12]})" if recognizer else ""))
    out(f"- calibration `{calib.version}` ({calib.status}); fold scored: **{part_target}**; trials cropped to {args.max_trial_s}s; enrollment always clean")
    out(f"- generators seen in calibration: {sorted(seen_generators) or 'none'}")
    out("- clips by (kind, generator, partition): " + ", ".join(f"{k}/{g}/{p}={n}" for (k, g, p), n in sorted(counts.items())))
    if notes:
        out("\n## Calibration derivation (calib fold)\n\n```")
        lines.extend(notes)
        out("```")
    out(f"\n## Results on the {part_target} fold\n")
    summary = score_fold(ctx, calib, part_target, seen_generators, out)
    if fp:
        summary["_frozen"] = fp
    out("## Security bar (docs/SECURITY_BAR.md)\n")
    out("| Row | Status | Detail |\n|---|---|---|")
    for key, status, detail in bar_status(summary, conditions):
        out(f"| {key} | **{status}** | {detail} |")
    out("\n## Evidence still missing\n")
    for m in ["Replay recordings (E/F): no data. The replay signal stays REPLAY_UNKNOWN.",
              "Real human speech saying challenge phrases (R10): only synthetic voices were available.",
              "Real phone calls and consented family recordings (R14): channels are simulated.",
              "A spoof detector trained on data disjoint from ASVspoof 2019 LA (R12): the wav2vec2-based checkpoints were unreachable.",
              "Commercial / current zero-shot cloners (XTTS, F5-TTS, ElevenLabs-class): only 2022 open-source generators could be run."]:
        out(f"- {m}")

    args.report.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    name = f"FINAL-{fp['policy_commit'][:10]}-{stamp}" if fp else f"dev-{stamp}"
    (args.report / f"{name}.md").write_text("\n".join(lines) + "\n")
    (args.report / f"{name}.json").write_text(json.dumps({"calibration": calib.version, "frozen": fp, "results": summary}, indent=1, default=float))
    print("\n".join(lines))
    print(f"\nreport written to {args.report}/{name}.md", file=sys.stderr)


if __name__ == "__main__":
    main()
