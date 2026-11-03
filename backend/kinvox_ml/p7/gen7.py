"""Phase 7 deterministic per-speaker utterance role allocation (`roles7`).

Why this exists (Phase 6 EARS trial starvation fix):
In Phase 6 (`kinvox_ml/p6/gen6.py:roles`), fixed greedy slicing assigned the first 3
clips by hash to `enrol`, the next 3 to `ref`, and the remainder (`rs[6:]`) to `trial`:

    out[spk] = {"enrol": rs[:3], "ref": rs[3:6], "trial": rs[6:]}

In `docs/eval/phase6/final_partition.json`, 105 of 106 EARS speakers had exactly 6 clips
extracted in `genuine.jsonl` (and 1 speaker, `ears:p090`, had 2 clips). Because `3 + 3 = 6`,
every single EARS speaker received **zero** `trial` clips (`by_corpus.ears.n == 0` in
`FINAL-P6.json`). That starved row `D1` (worst final genuine corpus rejection, which needs
>= 300 trials per corpus across >= 2 corpora) into `INSUFFICIENT DATA`, left `G1-G4` and
`I1-I2` single-corpus (`crema_d` only), and left `F1`/`X3` with 91 genuine calls (< 100).

Phase 7 role allocation (`roles7`) preserves historical Phase 6 `gen6.roles` untouched while
preventing trial starvation for speakers with 5-8 clips:
  * Deterministic ordering by SHA-256 (`kinvox-p7-roles:<clip_id>`), with duplicate `clip_id`
    detection (raises ValueError on duplicate clip IDs).
  * Strict pairwise disjointness across `enrol`, `ref`, and `trial`: an attack reference
    is never an enrolment clip, and a trial is never an enrolment or reference clip.
  * Adaptive balanced allocation when a speaker has enough clips (`n >= 5`) to participate
    in all three roles without starving `trial`:
      - `n >= 8` (e.g. CREMA-D 20 clips): 3 `enrol`, 3 `ref`, `n - 6` (`>= 2`) `trial`
      - `n == 7`: 3 `enrol`, 2 `ref`, 2 `trial`
      - `n == 6` (e.g. EARS 6-clip speakers): 2 `enrol`, 2 `ref`, 2 `trial`
      - `n == 5`: 2 `enrol`, 2 `ref`, 1 `trial`
      - `n < 5`: insufficient clips for full 3-role participation; returns empty `trial`
        (`eligible_for_eval = False`) so `filter_eligible_speakers()` or `freeze7` can
        explicitly exclude or flag under-provisioned speakers rather than silently
        enrolling them with zero trials.
"""

from __future__ import annotations

import collections
import hashlib
from typing import Iterable

ROLE_SALT = "kinvox-p7-roles"
TARGET_ENROL = 3
TARGET_REF = 3
MIN_ENROL = 2
MIN_REF = 2
MIN_TRIAL = 1


def _h(*parts: object) -> str:
    return hashlib.sha256(":".join(map(str, parts)).encode()).hexdigest()


def allocate_counts(
    n_clips: int,
    target_enrol: int = TARGET_ENROL,
    target_ref: int = TARGET_REF,
    min_enrol: int = MIN_ENROL,
    min_ref: int = MIN_REF,
    min_trial: int = MIN_TRIAL,
) -> tuple[int, int, int]:
    """Return `(n_enrol, n_ref, n_trial)` for a speaker with `n_clips` total clips.

    Guarantees:
      1. `n_enrol + n_ref + n_trial <= n_clips` (and `== n_clips` whenever `n_clips >= min_total`).
      2. If `n_clips >= min_enrol + min_ref + min_trial` (default 5), then:
           - `n_enrol >= min_enrol` (up to `target_enrol`)
           - `n_ref >= min_ref` (up to `target_ref`)
           - `n_trial >= min_trial` (never starved to zero!)
         Specifically, for a 6-clip speaker with defaults `(3, 3, 2, 2, 1)`, this allocates
         `(2, 2, 2)` — two enrolment clips, two attacker reference clips, and two trial clips.
      3. If `n_clips < min_enrol + min_ref + min_trial`, the speaker cannot satisfy all three
         disjoint roles and receives `n_trial = 0` so downstream validators can flag or drop them.
    """
    if n_clips < 0:
        raise ValueError(f"n_clips must be non-negative, got {n_clips}")
    if min_enrol < 1 or min_ref < 1 or min_trial < 1:
        raise ValueError("min_enrol, min_ref, and min_trial must each be >= 1")
    if target_enrol < min_enrol or target_ref < min_ref:
        raise ValueError("target_enrol and target_ref must be >= their respective minimums")

    min_total = min_enrol + min_ref + min_trial
    if n_clips < min_total:
        e = min(n_clips, min_enrol)
        r = min(max(0, n_clips - e), min_ref)
        return (e, r, 0)

    # Start at minimum viable role counts, then reserve at least 2 trial clips when n_clips >= min_total + 1
    # before expanding enrol and ref up to their target counts (3 each).
    e, r = min_enrol, min_ref
    rem = n_clips - (e + r)
    preferred_min_trial = max(min_trial, 2) if n_clips >= (min_enrol + min_ref + 2) else min_trial

    while e < target_enrol and rem > preferred_min_trial:
        e += 1
        rem -= 1
    while r < target_ref and rem > preferred_min_trial:
        r += 1
        rem -= 1

    return (e, r, rem)


def roles7(
    recs: Iterable[dict],
    *,
    salt: str = ROLE_SALT,
    target_enrol: int = TARGET_ENROL,
    target_ref: int = TARGET_REF,
    min_enrol: int = MIN_ENROL,
    min_ref: int = MIN_REF,
    min_trial: int = MIN_TRIAL,
) -> dict[str, dict[str, list[dict]]]:
    """Deterministically assign each speaker's clips into disjoint `enrol`, `ref`, and `trial` lists.

    Raises `ValueError` if any `clip_id` appears more than once in `recs` or if a record is
    missing `speaker` or `clip_id`.
    """
    by: dict[str, list[dict]] = collections.defaultdict(list)
    seen_clips: set[str] = set()
    for r in recs:
        if "speaker" not in r or "clip_id" not in r:
            raise ValueError(f"record missing 'speaker' or 'clip_id': {r!r}")
        cid = str(r["clip_id"])
        if cid in seen_clips:
            raise ValueError(f"duplicate clip_id {cid!r} in role allocation input")
        seen_clips.add(cid)
        by[str(r["speaker"])].append(r)

    out: dict[str, dict[str, list[dict]]] = {}
    for spk in sorted(by):
        rs = sorted(by[spk], key=lambda r: _h(salt, r["clip_id"]))
        n_e, n_r, n_t = allocate_counts(
            len(rs),
            target_enrol=target_enrol,
            target_ref=target_ref,
            min_enrol=min_enrol,
            min_ref=min_ref,
            min_trial=min_trial,
        )
        enrol_clips = rs[:n_e]
        ref_clips = rs[n_e : n_e + n_r]
        trial_clips = rs[n_e + n_r : n_e + n_r + n_t] if n_t > 0 else []
        out[spk] = {"enrol": enrol_clips, "ref": ref_clips, "trial": trial_clips}
    return out


def summarize_roles7(role_map: dict[str, dict[str, list[dict]]]) -> dict:
    """Summarize role allocation per corpus and speaker eligibility."""
    by_corpus: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {
            "speakers_total": 0,
            "speakers_with_trials": 0,
            "speakers_starved": 0,
            "enrol_clips": 0,
            "ref_clips": 0,
            "trial_clips": 0,
        }
    )
    starved_speakers: list[str] = []
    for spk, r in sorted(role_map.items()):
        corpus = spk.split(":", 1)[0] if ":" in spk else "unknown"
        c = by_corpus[corpus]
        c["speakers_total"] += 1
        c["enrol_clips"] += len(r["enrol"])
        c["ref_clips"] += len(r["ref"])
        c["trial_clips"] += len(r["trial"])
        if len(r["trial"]) > 0 and len(r["enrol"]) >= MIN_ENROL and len(r["ref"]) >= MIN_REF:
            c["speakers_with_trials"] += 1
        else:
            c["speakers_starved"] += 1
            starved_speakers.append(spk)
    return {
        "by_corpus": dict(sorted(by_corpus.items())),
        "starved_speakers": starved_speakers,
    }
