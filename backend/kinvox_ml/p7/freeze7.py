"""Phase 7 pre-freeze evaluation safeguards, Wilson confidence-bound mathematics,
and one-shot final evaluation freeze guard (`freeze7`).

    python -m kinvox_ml.p7.freeze7 validate <partition.json>   # deterministic pre-freeze validation
    python -m kinvox_ml.p7.freeze7 write <partition.json>      # validates partition + clean tree -> FROZEN7.json
    python -m kinvox_ml.p7.freeze7 check <partition.json>      # verifies both policy and partition against freeze

Why this exists:
In Phase 6 (`docs/EVALUATION_PHASE6.md`, `docs/eval/phase6/FINAL-P6.md`), five security-bar
rows (`F1`, `X3`, `D1`, `P1`, `P2`) were lost to `INSUFFICIENT DATA` and two rows (`F2`, `R2`)
failed on sample size rather than observed errors:
  1. `EARS` had 106 speakers in `final_partition.json`, but `gen6.roles` consumed all 6 clips
     per speaker for `enrol` (3) and `ref` (3), leaving **0 trial clips** and **0 trial speakers**
     for `ears`. That caused `D1` (worst final corpus rejection, >= 300 trials per corpus) to fail
     with `INSUFFICIENT DATA`, left `G1-G4` single-corpus, and left `F1`/`X3` with 91 genuine calls
     (< 100 call minimum).
  2. `F2` (benign automation mislabelled as impersonation, requiring 95% Wilson upper bound <= 1%)
     was planned with only `n = 60` calls (180 clips / 3 per call). Even with **zero** observed
     errors (`0/60`), the 95% Wilson upper bound (`z = 1.96`) is `0.0602` (`6.0% > 1.0%`). By
     direct Wilson math, `k = 0` requires `n = ceil(z^2 * (1 - u) / u) = ceil(3.8416 * 99) = 381`
     calls to achieve a 95% Wilson upper bound `<= 1.0%` (`wilson(0, 381)[1] == 0.009983 <= 0.01`).
     A partition with 60 automation calls was mathematically impossible to pass before any model ran.

`freeze7.py` makes such silent specification and sample-size failures impossible:
  * Calculates Wilson 95% confidence-interval requirements directly from the closed-form / exact
    Wilson score equations (`wilson`, `min_samples_for_upper_bound`, `min_samples_for_lower_bound`,
    `max_failures_for_upper_bound`, `min_successes_for_lower_bound`) — never unexplained magic
    constants — while also enforcing the explicit sample minimums from the security bar.
  * Validates dataset partitions (`validate_partition_plan`) for:
      - `partition_sha256` integrity
      - zero overlap with historical development/final splits or duplicate speaker/clip assignments
      - pairwise disjointness of `enrol`, `ref`, and `trial` clips per speaker
      - minimum trial-bearing speakers (`>= 30`) and trial windows (`>= 300`) per final genuine corpus
      - attack target validity (all targets must be enrolled final speakers with `>= 2` reference clips)
      - mathematical Wilson confidence-bound feasibility for every security-bar row (`G1-G4`, `F1`,
        `F2`, `I1`, `I2`, `A1-A5`, `T2`, `R1`, `R2`, `D1`, `X1-X3`).
  * Refuses to write `FROZEN7.json` if `validate_partition_plan` reports any violation, if final
    generator outputs already exist on disk, if the git working tree is dirty, or if `FROZEN7.json`
    already exists.
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

PKG = Path(__file__).resolve().parent            # kinvox_ml/p7
ML = PKG.parent                                   # kinvox_ml
BACKEND = ML.parent
REPO = BACKEND.parent
FROZEN7 = PKG / "FROZEN7.json"
STARTED7 = PKG / "FINAL_STARTED7.json"
FINAL_GEN7 = BACKEND / "p7_data" / "final_gen"

DEFAULT_Z = 1.96  # 95% two-sided normal quantile used throughout Kinvox SECURITY_BAR docs

POLICY_FILES7 = [
    "p7/gen7.py",
    "p7/freeze7.py",
]
# Phase 7 requires a newly reviewed security bar before any freeze can be written.
# Phase 6 artifacts remain guarded by the separate freeze6 integrity check.
DOC_FILES7 = [
    "docs/KINVOX_CM_SECURITY_BAR_PHASE7.md",
]

# Corpora already used in Phases 1-6 development.
HISTORICAL_DEV_CORPORA = frozenset({
    "vctk56",
    "librispeech",
    "speech_commands",
    "audiomnist",
    "fsdd",
    "voices",
})
PHASE6_SCORED_FINAL_CORPORA = frozenset({
    "crema_d",
    "ears",
})


# --------------------------------------------------------------------------- Wilson mathematics


def wilson(k: int, n: int, z: float = DEFAULT_Z) -> tuple[float, float]:
    """Return `(lower, upper)` 95% Wilson score interval for `k` events in `n` trials."""
    if n < 0 or k < 0 or k > n:
        raise ValueError(f"invalid Binomial counts k={k}, n={n}")
    if n == 0:
        return (float("nan"), float("nan"))
    if z <= 0 or not math.isfinite(z):
        raise ValueError(f"z must be positive and finite, got {z}")
    p = k / n
    z2 = z * z
    d = 1.0 + z2 / n
    c = (p + z2 / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def min_samples_for_upper_bound(
    max_upper: float,
    k: int = 0,
    z: float = DEFAULT_Z,
) -> int:
    """Compute the exact minimum sample size `n` such that `wilson(k, n, z)[1] <= max_upper`.

    Derived directly from the Wilson upper bound equation:
      * A target `max_upper <= 0` or `>= 1` raises `ValueError` (impossible or degenerate target).
      * For `k == 0`, solving `z^2 / (n + z^2) <= u` gives the closed-form lower bound:
            n >= z^2 * (1 - u) / u
      * For `k > 0`, `wilson(k, n)[1]` is strictly decreasing in `n` for `n >= k` and converges
        to `0` as `n -> inf`; we solve the quadratic analytical root and verify the exact integer
        `n` with `wilson(k, n, z)[1] <= max_upper`.
    """
    if not math.isfinite(max_upper) or max_upper <= 0.0 or max_upper >= 1.0:
        raise ValueError(
            f"impossible Wilson upper-bound target max_upper={max_upper}: must be in (0, 1)"
        )
    if k < 0:
        raise ValueError(f"k must be >= 0, got {k}")
    if z <= 0 or not math.isfinite(z):
        raise ValueError(f"z must be positive and finite, got {z}")

    z2 = z * z
    u = max_upper
    if k == 0:
        n_est = max(1, int(math.ceil(z2 * (1.0 - u) / u)) - 1)
    else:
        root_n = (math.sqrt(z2 * u * (1.0 - u) + 4.0 * u * k) + z * math.sqrt(u * (1.0 - u))) / (2.0 * u)
        n_est = max(k, int(math.floor(root_n * root_n)) - 2)

    n = max(1, k, n_est)
    while wilson(k, n, z)[1] > u:
        n += 1
    while n > max(1, k) and wilson(k, n - 1, z)[1] <= u:
        n -= 1
    return n


def min_samples_for_lower_bound(
    min_lower: float,
    misses: int = 0,
    z: float = DEFAULT_Z,
) -> int:
    """Compute the exact minimum sample size `n` (with `k = n - misses` successes) such that
    `wilson(n - misses, n, z)[0] >= min_lower`.

    By symmetry of the Wilson interval (`wilson(n - misses, n)[0] == 1 - wilson(misses, n)[1]`),
    `wilson(n - misses, n)[0] >= min_lower` is mathematically identical to
    `wilson(misses, n)[1] <= 1 - min_lower`.
    """
    if not math.isfinite(min_lower) or min_lower <= 0.0 or min_lower >= 1.0:
        raise ValueError(
            f"impossible Wilson lower-bound target min_lower={min_lower}: must be in (0, 1)"
        )
    if misses < 0:
        raise ValueError(f"misses must be >= 0, got {misses}")
    return min_samples_for_upper_bound(1.0 - min_lower, k=misses, z=z)


def max_failures_for_upper_bound(n: int, max_upper: float, z: float = DEFAULT_Z) -> int:
    """Return the maximum integer failure count `k` (`0 <= k <= n`) such that
    `wilson(k, n, z)[1] <= max_upper`, or `-1` if even `k = 0` cannot meet `max_upper` at sample size `n`."""
    if n <= 0:
        return -1
    if not math.isfinite(max_upper) or max_upper <= 0.0 or max_upper >= 1.0:
        raise ValueError(
            f"impossible Wilson upper-bound target max_upper={max_upper}: must be in (0, 1)"
        )
    if wilson(0, n, z)[1] > max_upper:
        return -1
    lo, hi = 0, n
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if wilson(mid, n, z)[1] <= max_upper:
            lo = mid
        else:
            hi = mid - 1
    return lo


def min_successes_for_lower_bound(n: int, min_lower: float, z: float = DEFAULT_Z) -> int | None:
    """Return the minimum integer success count `k` (`0 <= k <= n`) such that
    `wilson(k, n, z)[0] >= min_lower`, or `None` if even `k = n` cannot meet `min_lower` at sample size `n`."""
    if n <= 0:
        return None
    if not math.isfinite(min_lower) or min_lower <= 0.0 or min_lower >= 1.0:
        raise ValueError(
            f"impossible Wilson lower-bound target min_lower={min_lower}: must be in (0, 1)"
        )
    max_misses = max_failures_for_upper_bound(n, 1.0 - min_lower, z=z)
    if max_misses < 0:
        return None
    return n - max_misses


# --------------------------------------------------------------------------- Security bar row specifications


@dataclass(frozen=True)
class BarRowSpec:
    """Formal specification of a security bar row's statistical bound and minimum data rules."""

    row_id: str
    description: str
    bound_kind: str          # "upper" | "lower"
    bound_target: float      # e.g. 0.05 for Wilson upper <= 5%, or 0.90 for Wilson lower >= 90%
    bar_min_samples: int     # explicit minimum sample count stated in the bar
    bar_min_speakers: int = 0
    unit: str = "trials"     # "trials" | "calls" | "clips" | "pairs" | "speakers"

    def wilson_min_samples(self, z: float = DEFAULT_Z) -> int:
        """Minimum sample count required by pure Wilson math under 0 errors / 0 misses."""
        if self.bound_kind == "upper":
            return min_samples_for_upper_bound(self.bound_target, k=0, z=z)
        if self.bound_kind == "lower":
            return min_samples_for_lower_bound(self.bound_target, misses=0, z=z)
        raise ValueError(f"unknown bound_kind {self.bound_kind!r}")

    def effective_min_samples(self, z: float = DEFAULT_Z) -> int:
        """A row requires AT LEAST `max(bar_min_samples, wilson_min_samples(z))` samples so that
        both the bar's stated floor and the mathematical 0-error Wilson bound are achievable."""
        return max(self.bar_min_samples, self.wilson_min_samples(z=z))


# Preserves every threshold and sample requirement from docs/KINVOX_CM_SECURITY_BAR_PHASE6.md,
# while computing the exact mathematical Wilson minimum alongside the bar's stated minimum.
SECURITY_BAR_SPECS: dict[str, BarRowSpec] = {s.row_id: s for s in [
    BarRowSpec("G1", "Genuine acceptance, clean (clip level)", "lower", 0.90, 300, 30, "trials"),
    BarRowSpec("G2", "Genuine acceptance, telephone group", "lower", 0.80, 300, 30, "trials"),
    BarRowSpec("G3", "Genuine acceptance, VoIP codecs", "lower", 0.85, 300, 30, "trials"),
    BarRowSpec("G4", "Genuine acceptance, noise and room groups", "lower", 0.75, 300, 30, "trials"),
    BarRowSpec("F1", "False warnings: genuine calls with >= 1 warning (streaming)", "upper", 0.05, 100, 30, "calls"),
    BarRowSpec("F2", "Benign automation without an identity claim mislabelled/warned", "upper", 0.01, 50, 0, "calls"),
    BarRowSpec("I1", "Impostor acceptance, clean, IDENTITY profile", "upper", 0.005, 2000, 0, "pairs"),
    BarRowSpec("I2", "Impostor acceptance, clean, STANDARD profile", "upper", 0.02, 2000, 0, "pairs"),
    BarRowSpec("A1", "Unseen-family validated target clones, all channels", "upper", 0.05, 200, 30, "clips"),
    BarRowSpec("A2", "Worst unseen synthetic family vs every final voiceprint", "upper", 0.02, 1000, 0, "pairs"),
    BarRowSpec("A3", "Seen-family clones on unseen speakers and domains", "upper", 0.05, 200, 30, "clips"),
    BarRowSpec("A5", "Worst channel group for clone acceptance", "upper", 0.10, 100, 0, "clips"),
    BarRowSpec("T2", "Clone calls reaching SUSPICIOUS within 10 s", "lower", 0.80, 60, 0, "calls"),
    BarRowSpec("R1", "Real-time voice conversion (kNN-VC in 1 s chunks) accepted", "upper", 0.05, 100, 0, "clips"),
    BarRowSpec("R2", "Clone speaking the issued challenge phrase accepted", "upper", 0.05, 100, 0, "clips"),
    BarRowSpec("D1", "Worst final genuine corpus: CM bona fide rejection", "upper", 0.15, 300, 30, "trials"),
    BarRowSpec("X1", "IDENTITY profile: A1 unseen-family target clones", "upper", 0.02, 200, 30, "clips"),
    BarRowSpec("X2", "GUARDIAN profile: A1 unseen-family target clones", "upper", 0.01, 200, 30, "clips"),
    BarRowSpec("X3", "GUARDIAN profile: F1 genuine calls with >= 1 warning", "upper", 0.20, 100, 30, "calls"),
]}


# --------------------------------------------------------------------------- Pre-freeze partition validator


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    corpus_summary: dict[str, dict] = field(default_factory=dict)
    row_feasibility: dict[str, dict] = field(default_factory=dict)
    wilson_requirements: dict[str, dict] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def _group_of_condition(cond: str) -> str:
    """Map a condition name to its Phase 6/7 channel group (`augment6.GROUPS6`) without heavy audio deps."""
    if cond == "clean":
        return "clean"
    if cond in ("g711u", "g711a", "gsm", "g726", "cell_chain", "tel_g711u", "tel_g711a", "tel_gsm", "tel_g726", "cellular_live", "telephone"):
        return "telephone"
    if cond in ("g722", "opus_nb8", "opus12", "voip_g722", "voip_opus_nb", "voip_opus_12k", "dac_roundtrip", "voip"):
        return "voip"
    if cond in ("babble15", "tv10", "music10", "noise_babble", "noise_music", "noise_tv", "noise_10db", "noise_20db", "noise"):
        return "noise"
    if cond in ("room_real", "speakerphone", "room"):
        return "room"
    return "other"


def validate_partition_plan(
    plan: dict,
    *,
    dev_speakers: set[str] | None = None,
    forbid_corpora: set[str] | frozenset[str] = HISTORICAL_DEV_CORPORA,
    min_corpora: int = 2,
    min_speakers_per_corpus: int = 30,
    min_trials_per_corpus: int = 300,
    min_enrol_clips: int = 2,
    min_ref_clips: int = 2,
    impostors_per_clean_trial: int = 10,
    automation_clips_per_call: int = 3,
    nonclone_families: tuple[str, ...] = ("toucan", "overflow", "neuralhmm"),
    held_out_clone_families: tuple[str, ...] = ("triaan_vc",),
    seen_clone_families: tuple[str, ...] = ("knnvc", "freevc"),
    custom_bar_specs: dict[str, BarRowSpec] | None = None,
    z: float = DEFAULT_Z,
) -> ValidationReport:
    """Deterministically validate a final evaluation partition plan before freezing.

    Checks:
      1. Structural & hash integrity (`partition_sha256` if present).
      2. Corpus count (`>= min_corpora`), forbidden historical development corpora overlap,
         duplicate speaker IDs, and speaker-level overlap with `dev_speakers`.
      3. Per-speaker clip role disjointness (`enrol`, `ref`, `trial` must be pairwise disjoint;
         no clip ID may be shared across different speakers or duplicated inside a role).
      4. Per-corpus speaker count (`>= min_speakers_per_corpus` with `>= 1` trial clip) and
         starvation detection (any speaker in `roles` with `0` trial clips or `< min_enrol_clips`
         enrolment clips is flagged).
      5. Per-corpus trial window count (`>= min_trials_per_corpus`, needed for `D1`).
      6. Attack target integrity (every target in `attack_targets` must belong to `speakers`,
         must have `>= min_enrol_clips` enrolment clips and `>= min_ref_clips` reference clips,
         and `>= 30` targets must have `>= 8` total clone attempts for `A4`).
      7. Direct Wilson confidence-bound feasibility for every security-bar row (`G1-G4`, `F1`,
         `F2`, `I1`, `I2`, `A1`, `A2`, `A3`, `A5`, `T2`, `R1`, `R2`, `D1`, `X1`, `X2`, `X3`),
         checking both the bar's minimum sample count and the exact sample size needed for a
         0-error / 0-miss result to satisfy the row's Wilson 95% bound.
    """
    errors: list[str] = []
    warnings: list[str] = []
    specs = dict(SECURITY_BAR_SPECS)
    if custom_bar_specs:
        specs.update(custom_bar_specs)

    # 0. Validate all bar specs for mathematical possibility upfront
    wilson_reqs: dict[str, dict] = {}
    for rid, spec in sorted(specs.items()):
        try:
            w_min = spec.wilson_min_samples(z=z)
            eff_min = spec.effective_min_samples(z=z)
            wilson_reqs[rid] = {
                "bound_kind": spec.bound_kind,
                "bound_target": spec.bound_target,
                "bar_min_samples": spec.bar_min_samples,
                "wilson_zero_error_min_samples": w_min,
                "effective_min_samples": eff_min,
                "bar_min_speakers": spec.bar_min_speakers,
                "unit": spec.unit,
            }
        except ValueError as exc:
            errors.append(f"bar_spec[{rid}]: {exc}")

    # 1. Partition hash integrity
    if "partition_sha256" in plan:
        body = {k: v for k, v in plan.items() if k != "partition_sha256"}
        expected_hash = hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        if plan["partition_sha256"] != expected_hash:
            errors.append(
                f"partition_sha256 mismatch: expected {expected_hash[:16]}..., got {str(plan['partition_sha256'])[:16]}..."
            )

    corpora = list(plan.get("corpora") or [])
    speakers_by_corpus: dict[str, list[str]] = plan.get("speakers") or {}
    roles_map: dict[str, dict[str, list[str]]] = plan.get("roles") or {}
    trial_conditions: dict[str, list[str]] = plan.get("trial_conditions") or {}
    attack_targets: dict[str, list[str]] = plan.get("attack_targets") or {}
    attack_plan: dict[str, int] = plan.get("attack_plan") or {}

    if len(corpora) < min_corpora:
        errors.append(f"corpora: requires at least {min_corpora} final corpora (for D1 cross-corpus check), got {len(corpora)}: {corpora}")

    if len(set(corpora)) != len(corpora):
        errors.append(f"corpora: duplicate corpus entries in {corpora}")

    # Phase 6 FINAL data are no longer untouched in Phase 7. This restriction cannot
    # be bypassed by supplying a custom historical-development corpus set.
    forbidden_used = sorted(set(corpora) & (set(forbid_corpora) | PHASE6_SCORED_FINAL_CORPORA))
    if forbidden_used:
        errors.append(f"corpora: development/historical corpora cannot be used in final partition: {forbidden_used}")

    # 2. Speakers & overlap checks
    all_speakers: list[str] = []
    seen_speakers: set[str] = set()
    duplicate_speakers: set[str] = set()
    for c in corpora:
        spks = speakers_by_corpus.get(c)
        if not spks:
            errors.append(f"speakers[{c}]: corpus has no speakers listed")
            continue
        for s in spks:
            if not str(s).startswith(f"{c}:"):
                errors.append(f"speakers[{c}]: speaker {s!r} does not have corpus prefix '{c}:'")
            if s in seen_speakers:
                duplicate_speakers.add(s)
            seen_speakers.add(s)
            all_speakers.append(s)

    if duplicate_speakers:
        errors.append(f"speakers: duplicate speaker IDs across partition: {sorted(duplicate_speakers)}")

    if dev_speakers:
        overlap = sorted(seen_speakers & set(dev_speakers))
        if overlap:
            errors.append(f"speakers: {len(overlap)} speaker(s) overlap with development split: {overlap[:10]}")

    # 3. Role disjointness, clip uniqueness, and speaker trial starvation
    global_clip_owner: dict[str, tuple[str, str]] = {}
    duplicate_clips: list[str] = []
    role_overlaps: list[str] = []
    starved_speakers_by_corpus: dict[str, list[str]] = collections.defaultdict(list)
    under_enrolled_by_corpus: dict[str, list[str]] = collections.defaultdict(list)
    under_ref_by_corpus: dict[str, list[str]] = collections.defaultdict(list)
    active_trial_speakers_by_corpus: dict[str, list[str]] = collections.defaultdict(list)
    trial_clips_by_corpus: dict[str, list[str]] = collections.defaultdict(list)

    for s in all_speakers:
        corpus = s.split(":", 1)[0]
        r = roles_map.get(s)
        if not r:
            errors.append(f"roles[{s}]: speaker missing from roles map")
            starved_speakers_by_corpus[corpus].append(s)
            continue
        enrol = list(r.get("enrol") or [])
        ref = list(r.get("ref") or [])
        trial = list(r.get("trial") or [])

        # Intra-speaker duplicate or overlapping clips
        set_e, set_r, set_t = set(enrol), set(ref), set(trial)
        if len(set_e) != len(enrol) or len(set_r) != len(ref) or len(set_t) != len(trial):
            duplicate_clips.append(f"{s}: duplicate clip within a role")
        if (set_e & set_r) or (set_e & set_t) or (set_r & set_t):
            role_overlaps.append(
                f"{s}: overlapping roles (enrol&ref={sorted(set_e & set_r)}, "
                f"enrol&trial={sorted(set_e & set_t)}, ref&trial={sorted(set_r & set_t)})"
            )

        for role_name, clip_list in (("enrol", enrol), ("ref", ref), ("trial", trial)):
            for cid in clip_list:
                prev = global_clip_owner.get(cid)
                if prev is not None and prev[0] != s:
                    duplicate_clips.append(f"clip {cid!r} shared across speakers {prev[0]} ({prev[1]}) and {s} ({role_name})")
                global_clip_owner[cid] = (s, role_name)

        if len(enrol) < min_enrol_clips:
            under_enrolled_by_corpus[corpus].append(s)
        if len(ref) < min_ref_clips:
            under_ref_by_corpus[corpus].append(s)
        if len(trial) == 0:
            starved_speakers_by_corpus[corpus].append(s)
        else:
            active_trial_speakers_by_corpus[corpus].append(s)
            trial_clips_by_corpus[corpus].extend(trial)

    if role_overlaps:
        errors.append(f"roles: {len(role_overlaps)} speaker(s) have overlapping enrol/ref/trial clips: {role_overlaps[:5]}")
    if duplicate_clips:
        errors.append(f"roles: {len(duplicate_clips)} duplicate or cross-speaker clip assignment(s): {duplicate_clips[:5]}")

    # 4. Per-corpus speaker & trial window counts + group distribution
    corpus_summary: dict[str, dict] = {}
    group_trials: dict[str, int] = collections.Counter()
    group_speakers: dict[str, set[str]] = collections.defaultdict(set)

    for c in corpora:
        total_spks = len(speakers_by_corpus.get(c) or [])
        trial_spks = len(active_trial_speakers_by_corpus[c])
        starved_spks = starved_speakers_by_corpus[c]
        under_enrol = under_enrolled_by_corpus[c]
        under_ref = under_ref_by_corpus[c]

        n_trial_windows = 0
        missing_cond_clips = 0
        for s in active_trial_speakers_by_corpus[c]:
            for cid in roles_map[s]["trial"]:
                conds = trial_conditions.get(cid)
                if not conds:
                    missing_cond_clips += 1
                    continue
                n_trial_windows += len(conds)
                for cond in conds:
                    g = _group_of_condition(cond)
                    group_trials[g] += 1
                    group_speakers[g].add(s)

        corpus_summary[c] = {
            "speakers_total": total_spks,
            "speakers_with_trials": trial_spks,
            "speakers_starved": len(starved_spks),
            "speakers_under_enrolled": len(under_enrol),
            "speakers_under_ref": len(under_ref),
            "trial_clips": len(trial_clips_by_corpus[c]),
            "trial_windows": n_trial_windows,
            "missing_condition_clips": missing_cond_clips,
        }

        if starved_spks:
            errors.append(
                f"corpus[{c}]: {len(starved_spks)}/{total_spks} speaker(s) have 0 trial clips "
                f"(trial starvation, e.g. {starved_spks[:5]})"
            )
        if under_enrol:
            errors.append(
                f"corpus[{c}]: {len(under_enrol)}/{total_spks} speaker(s) have < {min_enrol_clips} enrol clips "
                f"(e.g. {under_enrol[:5]})"
            )
        if under_ref:
            errors.append(
                f"corpus[{c}]: {len(under_ref)}/{total_spks} speaker(s) have < {min_ref_clips} ref clips "
                f"(unattackable targets, e.g. {under_ref[:5]})"
            )
        if trial_spks < min_speakers_per_corpus:
            errors.append(
                f"corpus[{c}]: only {trial_spks} speakers with trial clips (requires >= {min_speakers_per_corpus})"
            )
        if n_trial_windows < min_trials_per_corpus:
            errors.append(
                f"corpus[{c}]: only {n_trial_windows} trial windows (requires >= {min_trials_per_corpus} for D1)"
            )
        if missing_cond_clips > 0:
            errors.append(
                f"corpus[{c}]: {missing_cond_clips} trial clip(s) missing from trial_conditions"
            )

    # 5. Attack target validation
    for att_name, targets in sorted(attack_targets.items()):
        if len(set(targets)) != len(targets):
            errors.append(f"attack_targets[{att_name}]: contains duplicate target speakers")
        unknown_t = [t for t in targets if t not in seen_speakers]
        if unknown_t:
            errors.append(f"attack_targets[{att_name}]: {len(unknown_t)} target(s) not in partition speakers: {unknown_t[:5]}")
        unattackable = [
            t for t in targets
            if t in roles_map and (len(roles_map[t].get("ref") or []) < min_ref_clips or len(roles_map[t].get("enrol") or []) < min_enrol_clips)
        ]
        if unattackable:
            errors.append(
                f"attack_targets[{att_name}]: {len(unattackable)} target(s) lack sufficient enrol/ref clips: {unattackable[:5]}"
            )

    # 6. Row-by-row sample count & Wilson confidence-bound feasibility
    row_feasibility: dict[str, dict] = {}

    def _check_row(row_id: str, planned_n: int, planned_speakers: int | None = None, note: str = "") -> None:
        if row_id not in specs or row_id not in wilson_reqs:
            return
        spec = specs[row_id]
        req = wilson_reqs[row_id]
        eff_min = req["effective_min_samples"]
        w_min = req["wilson_zero_error_min_samples"]
        bar_min = req["bar_min_samples"]
        spk_min = req["bar_min_speakers"]

        best_ci = wilson(0, planned_n, z=z) if spec.bound_kind == "upper" else wilson(planned_n, planned_n, z=z)
        if spec.bound_kind == "upper":
            max_k = max_failures_for_upper_bound(planned_n, spec.bound_target, z=z)
            wilson_feasible = max_k >= 0
            best_bound_val = best_ci[1]
        else:
            min_k = min_successes_for_lower_bound(planned_n, spec.bound_target, z=z)
            max_k = (planned_n - min_k) if min_k is not None else -1
            wilson_feasible = min_k is not None
            best_bound_val = best_ci[0]

        samples_ok = planned_n >= eff_min
        speakers_ok = True if spk_min == 0 or planned_speakers is None else (planned_speakers >= spk_min)
        row_ok = samples_ok and speakers_ok and wilson_feasible

        row_feasibility[row_id] = {
            "ok": row_ok,
            "planned_samples": int(planned_n),
            "planned_speakers": int(planned_speakers) if planned_speakers is not None else None,
            "bar_min_samples": bar_min,
            "wilson_zero_error_min_samples": w_min,
            "effective_min_samples": eff_min,
            "bar_min_speakers": spk_min,
            "bound_kind": spec.bound_kind,
            "bound_target": spec.bound_target,
            "best_possible_bound_at_planned_n": round(best_bound_val, 6) if math.isfinite(best_bound_val) else None,
            "max_allowable_errors_or_misses": int(max_k),
            "note": note,
        }
        if not wilson_feasible:
            errors.append(
                f"row[{row_id}] ({spec.description}): mathematically impossible to satisfy 95% Wilson "
                f"{spec.bound_kind} bound {spec.bound_target:.2%} with planned n={planned_n} {spec.unit} "
                f"(even with 0 errors/misses, bound is {best_bound_val:.2%}; Wilson math requires n >= {w_min})"
            )
        elif not samples_ok:
            errors.append(
                f"row[{row_id}] ({spec.description}): planned n={planned_n} {spec.unit} < required "
                f"effective minimum {eff_min} (bar min={bar_min}, Wilson 0-error min={w_min})"
            )
        if not speakers_ok:
            errors.append(
                f"row[{row_id}] ({spec.description}): planned speakers={planned_speakers} < required minimum {spk_min}"
            )

    # G1-G4 genuine channel group rows
    _check_row("G1", group_trials["clean"], len(group_speakers["clean"]))
    _check_row("G2", group_trials["telephone"], len(group_speakers["telephone"]))
    _check_row("G3", group_trials["voip"], len(group_speakers["voip"]))
    noise_room_n = group_trials["noise"] + group_trials["room"]
    noise_room_spks = len(group_speakers["noise"] | group_speakers["room"])
    _check_row("G4", noise_room_n, noise_room_spks)

    # D1 worst corpus bona fide rejection
    if corpora:
        worst_c = min(corpora, key=lambda c: corpus_summary[c]["trial_windows"])
        _check_row(
            "D1",
            corpus_summary[worst_c]["trial_windows"],
            corpus_summary[worst_c]["speakers_with_trials"],
            note=f"min-trial corpus: {worst_c}",
        )

    # F1 & X3 genuine streaming calls (1 call per speaker with trial clips, or explicit planned count)
    total_trial_speakers = sum(len(v) for v in active_trial_speakers_by_corpus.values())
    claimed_genuine_calls = int(
        plan.get("planned_counts", {}).get("genuine_calls", total_trial_speakers)
    )
    if claimed_genuine_calls < 0 or claimed_genuine_calls > total_trial_speakers:
        errors.append(
            f"planned_counts.genuine_calls={claimed_genuine_calls} exceeds supported "
            f"capacity of {total_trial_speakers} (one planned session per trial-bearing speaker)"
        )
    planned_genuine_calls = max(0, min(claimed_genuine_calls, total_trial_speakers))
    _check_row("F1", planned_genuine_calls, total_trial_speakers)
    _check_row("X3", planned_genuine_calls, total_trial_speakers)

    # F2 benign automation calls (non-cloning clips joined 3 per call, or explicit planned count)
    nonclone_clips = sum(int(attack_plan.get(f, 0)) for f in nonclone_families)
    if automation_clips_per_call <= 0:
        raise ValueError("automation_clips_per_call must be positive")
    auto_capacity = nonclone_clips // automation_clips_per_call
    claimed_auto_calls = int(plan.get("planned_counts", {}).get("automation_calls", auto_capacity))
    if claimed_auto_calls < 0 or claimed_auto_calls > auto_capacity:
        errors.append(
            f"planned_counts.automation_calls={claimed_auto_calls} exceeds supported "
            f"capacity of {auto_capacity} from {nonclone_clips} planned non-cloning clips "
            f"({automation_clips_per_call}/call)"
        )
    planned_auto_calls = max(0, min(claimed_auto_calls, auto_capacity))
    _check_row("F2", planned_auto_calls, None, note=f"from {nonclone_clips} non-cloning clips ({automation_clips_per_call}/call)")

    # I1 & I2 impostor pairs on clean trials
    n_enrolled_valid = sum(
        1 for s in all_speakers
        if s in roles_map and len(roles_map[s].get("enrol") or []) >= min_enrol_clips
    )
    pairs_per_clean = min(impostors_per_clean_trial, max(0, n_enrolled_valid - 1))
    planned_impostor_pairs = group_trials["clean"] * pairs_per_clean
    _check_row("I1", planned_impostor_pairs, None)
    _check_row("I2", planned_impostor_pairs, None)

    # A1, X1, X2 held-out validated target-speaker clones
    a1_clips = 0
    a1_spks: set[str] = set()
    for fam in held_out_clone_families:
        tgts = [
            t for t in (attack_targets.get(fam) or [])
            if t in roles_map and len(roles_map[t].get("ref") or []) >= min_ref_clips
        ]
        per_tgt = int(attack_plan.get(fam, 0))
        a1_clips += len(tgts) * per_tgt
        a1_spks.update(tgts)
    _check_row("A1", a1_clips, len(a1_spks))
    _check_row("X1", a1_clips, len(a1_spks))
    _check_row("X2", a1_clips, len(a1_spks))

    # A2 unseen synthetic family vs every final voiceprint (pairs per family)
    a2_min_pairs = 0
    a2_worst_fam = "none"
    if nonclone_families:
        fam_pairs = {f: int(attack_plan.get(f, 0)) * n_enrolled_valid for f in nonclone_families}
        a2_worst_fam, a2_min_pairs = min(fam_pairs.items(), key=lambda kv: kv[1])
    _check_row("A2", a2_min_pairs, None, note=f"smallest family: {a2_worst_fam}")

    # A3 seen-family clones on unseen speakers
    a3_clips = 0
    a3_spks: set[str] = set()
    for fam in seen_clone_families:
        tgts = [
            t for t in (attack_targets.get(fam) or [])
            if t in roles_map and len(roles_map[t].get("ref") or []) >= min_ref_clips
        ]
        per_tgt = int(attack_plan.get(fam, 0))
        a3_clips += len(tgts) * per_tgt
        a3_spks.update(tgts)
    _check_row("A3", a3_clips, len(a3_spks))

    # A4 speaker-level compromise (>= 30 speakers with >= 8 clone attempts each)
    attempts_per_spk: dict[str, int] = collections.Counter()
    for fam in tuple(held_out_clone_families) + tuple(seen_clone_families):
        per_tgt = int(attack_plan.get(fam, 0))
        for t in attack_targets.get(fam) or []:
            if t in roles_map and len(roles_map[t].get("ref") or []) >= min_ref_clips:
                attempts_per_spk[t] += per_tgt
    eligible_a4_spks = sum(1 for _, cnt in attempts_per_spk.items() if cnt >= 8)
    row_feasibility["A4"] = {
        "ok": eligible_a4_spks >= 30,
        "eligible_speakers_with_8_attempts": eligible_a4_spks,
        "required_speakers": 30,
    }
    if eligible_a4_spks < 30:
        errors.append(
            f"row[A4]: only {eligible_a4_spks} speaker(s) have >= 8 planned clone attempts (requires >= 30)"
        )

    # T2 streaming clone calls (1 call per (generator, target) pair across clone families)
    planned_clone_calls = sum(
        len([
            t for t in (attack_targets.get(fam) or [])
            if t in roles_map and len(roles_map[t].get("ref") or []) >= min_ref_clips
        ])
        for fam in tuple(held_out_clone_families) + tuple(seen_clone_families)
        if int(attack_plan.get(fam, 0)) > 0
    )
    _check_row("T2", planned_clone_calls, None)

    # R1 real-time voice conversion & R2 challenge clones
    r1_tgts = [
        t for t in (attack_targets.get("knnvc_rt") or [])
        if t in roles_map and len(roles_map[t].get("ref") or []) >= min_ref_clips
    ]
    r1_clips = int(attack_plan.get("knnvc_rt", 0)) if r1_tgts else 0
    raw_r1_tgts = attack_targets.get("knnvc_rt") or []
    if raw_r1_tgts:
        r1_clips = sum(
            1 for i in range(int(attack_plan.get("knnvc_rt", 0)))
            if raw_r1_tgts[i % len(raw_r1_tgts)] in r1_tgts
        )
    _check_row("R1", r1_clips, len(r1_tgts))

    raw_r2_tgts = attack_targets.get("challenge") or []
    r2_tgts = [
        t for t in raw_r2_tgts
        if t in roles_map and len(roles_map[t].get("ref") or []) >= min_ref_clips
    ]
    r2_clips = 0
    if raw_r2_tgts:
        r2_clips = sum(
            1 for i in range(int(attack_plan.get("challenge", 0)))
            if raw_r2_tgts[i % len(raw_r2_tgts)] in r2_tgts
        )
    _check_row("R2", r2_clips, len(r2_tgts))

    # A5: every planned attack attempt needs an explicit channel. Dividing an
    # aggregate count into equal buckets cannot prove coverage.
    expected: set[tuple[str, str, int]] = set()
    for fam in tuple(held_out_clone_families) + tuple(seen_clone_families):
        for speaker in attack_targets.get(fam) or []:
            if speaker in roles_map:
                expected.update((fam, speaker, i) for i in range(max(0, int(attack_plan.get(fam, 0)))))
    for fam in ("knnvc_rt", "challenge"):
        targets = attack_targets.get(fam) or []
        if targets:
            expected.update(
                (fam, targets[i % len(targets)], i)
                for i in range(max(0, int(attack_plan.get(fam, 0))))
            )

    assignments = plan.get("clone_condition_assignments")
    if not isinstance(assignments, list):
        errors.append("clone_condition_assignments: explicit per-attempt channel plan is required for A5")
        assignments = []
    actual: set[tuple[str, str, int]] = set()
    group_clones: collections.Counter[str] = collections.Counter()
    for item in assignments:
        if not isinstance(item, dict):
            errors.append("clone_condition_assignments: entries must be objects")
            continue
        try:
            key = (str(item["family"]), str(item["speaker"]), int(item["attempt_index"]))
            cond = str(item["condition"])
        except (KeyError, TypeError, ValueError):
            errors.append("clone_condition_assignments: malformed attempt record")
            continue
        if key in actual:
            errors.append(f"clone_condition_assignments: duplicate attempt {key}")
        actual.add(key)
        if key not in expected:
            errors.append(f"clone_condition_assignments: unexpected attempt {key}")
            continue
        group = _group_of_condition(cond)
        if group not in ("clean", "telephone", "voip", "noise", "room"):
            errors.append(f"clone_condition_assignments: unknown/unsupported condition {cond!r} for {key}")
            continue
        group_clones[group] += 1
    missing = expected - actual
    if missing:
        errors.append(f"clone_condition_assignments: {len(missing)} planned clone attempt(s) are missing: {sorted(missing)[:3]}")
    required_groups = ("clean", "telephone", "voip", "noise", "room")
    for group in required_groups:
        if group_clones[group] < 100:
            errors.append(f"row[A5]: channel group {group} has {group_clones[group]} planned clone clips (< 100)")
    _check_row(
        "A5", min(group_clones[g] for g in required_groups), None,
        note="minimum per-channel group from explicit planned clone attempt assignments",
    )

    return ValidationReport(
        ok=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        corpus_summary=corpus_summary,
        row_feasibility=row_feasibility,
        wilson_requirements=wilson_reqs,
    )


# --------------------------------------------------------------------------- Phase 7 freeze & one-shot guard


def policy_hash7(partition_path: Path | str) -> str:
    """Fingerprint required policy files, the Phase 7 bar, and the exact partition.

    Missing inputs fail closed. A missing security bar cannot be replaced with
    a sentinel that accidentally matches another missing-file state.
    """
    p_path = Path(partition_path)
    if not p_path.is_file():
        raise FileNotFoundError(f"Phase 7 partition file is required: {p_path}")
    h = hashlib.sha256()
    for rel in POLICY_FILES7:
        p = ML / rel
        if not p.is_file():
            raise FileNotFoundError(f"missing required Phase 7 policy file: {p}")
        h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
    for rel in DOC_FILES7:
        p = REPO / rel
        if not p.is_file():
            raise FileNotFoundError(f"missing required Phase 7 security bar: {p}")
        h.update(rel.encode() + b"\0" + p.read_bytes() + b"\0")
    h.update(b"partition\0" + p_path.read_bytes() + b"\0")
    return h.hexdigest()


def final_outputs_exist7(final_gen_dir: Path | None = None) -> list[str]:
    d = final_gen_dir or FINAL_GEN7
    return sorted(str(p) for p in d.rglob("*.wav"))[:5] if d.exists() else []


def write_freeze7(
    partition_path: Path | str,
    *,
    dev_speakers: set[str] | None = None,
    forbid_corpora: set[str] | frozenset[str] = HISTORICAL_DEV_CORPORA,
    require_clean_git: bool = True,
) -> Path:
    """Validate `partition_path` and write `FROZEN7.json` if and only if all pre-freeze safeguards pass."""
    p_path = Path(partition_path)
    if not p_path.exists():
        raise FileNotFoundError(f"partition file not found: {p_path}")

    plan = json.loads(p_path.read_text())
    report = validate_partition_plan(plan, dev_speakers=dev_speakers, forbid_corpora=forbid_corpora)
    if not report.ok:
        joined = "\n  - ".join(report.errors)
        raise ValueError(f"refusing to freeze invalid evaluation partition ({len(report.errors)} error(s)):\n  - {joined}")

    if final_outputs_exist7():
        raise PermissionError("FINAL generator output already exists: the freeze must precede final generation")
    if FROZEN7.exists():
        raise PermissionError("FROZEN7.json already exists: Phase 7 may only be frozen once")

    if require_clean_git:
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "kinvox_ml/p7"],
            cwd=BACKEND,
            capture_output=True,
            text=True,
        ).stdout.strip()
        if dirty:
            raise PermissionError(f"commit Phase 7 changes before freezing:\n{dirty}")

    commit_proc = subprocess.run(["git", "rev-parse", "HEAD"], cwd=BACKEND, capture_output=True, text=True)
    commit_sha = commit_proc.stdout.strip() if commit_proc.returncode == 0 else "unknown"

    rec = {
        "policy_sha256": policy_hash7(p_path),
        "partition_sha256": plan.get("partition_sha256") or hashlib.sha256(p_path.read_bytes()).hexdigest(),
        "policy_commit": commit_sha,
        "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "files": POLICY_FILES7 + DOC_FILES7,
        "final_generator_outputs_at_freeze": 0,
        "validation_summary": {
            "ok": report.ok,
            "corpora": report.corpus_summary,
        },
    }
    FROZEN7.write_text(json.dumps(rec, indent=1))
    return FROZEN7


def require_frozen7(partition_path: Path | str) -> dict:
    """Verify that Phase 7 is frozen and the policy/partition fingerprint has not drifted."""
    if not FROZEN7.exists():
        raise PermissionError("Phase 7 is not frozen: FINAL generation and evaluation are refused")
    rec = json.loads(FROZEN7.read_text())
    if rec["policy_sha256"] != policy_hash7(partition_path):
        raise PermissionError("policy or partition changed after the freeze: the final set would become development data")
    return rec


def start_final7(partition_path: Path | str) -> dict:
    """One-shot final evaluation start guard for Phase 7."""
    rec = require_frozen7(partition_path)
    if STARTED7.exists():
        raise PermissionError(f"Phase 7 final evaluation already started: {STARTED7.read_text()[:200]}")
    s = {
        "policy_sha256": rec["policy_sha256"],
        "partition_sha256": rec.get("partition_sha256"),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    STARTED7.write_text(json.dumps(s, indent=1))
    return s


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args and args[0] == "check":
        if len(args) != 2:
            print("usage: python -m kinvox_ml.p7.freeze7 check <partition.json>", file=sys.stderr)
            return 2
        try:
            rec = require_frozen7(Path(args[1]))
        except (PermissionError, FileNotFoundError, ValueError, KeyError) as exc:
            print(f"Phase 7 freeze check FAILED: {exc}", file=sys.stderr)
            return 1
        print(rec["policy_sha256"], "matches FROZEN7.json")
        return 0
    if not args:
        print("usage: python -m kinvox_ml.p7.freeze7 <validate|write|check> <partition.json>", file=sys.stderr)
        return 2
    if args[0] == "validate":
        if len(args) < 2:
            print("usage: python -m kinvox_ml.p7.freeze7 validate <partition.json>", file=sys.stderr)
            return 2
        plan = json.loads(Path(args[1]).read_text())
        rep = validate_partition_plan(plan)
        print(json.dumps(rep.to_dict(), indent=1))
        return 0 if rep.ok else 1
    if args[0] == "write":
        if len(args) < 2:
            print("usage: python -m kinvox_ml.p7.freeze7 write <partition.json>", file=sys.stderr)
            return 2
        out = write_freeze7(Path(args[1]))
        print(out)
        return 0
    print(f"unknown command {args[0]!r}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
