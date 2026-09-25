"""Speaker and generator-family partitions for Kinvox-CM, and the guards that enforce them.

Speakers
    vctk56       58 VCTK speakers from MS-SNSD, never used before Phase 5. Ranked by
                 sha256("kinvox-p5-vctk56:<id>"): the first 30 are FINAL, the next 10 CALIB,
                 the rest TRAIN.
    librispeech  every LibriSpeech speaker in the Phase 3/4 trees. All of them were scored in
                 earlier phases, so none can be FINAL. sha256("kinvox-p5-libri:<id>") < 0.7
                 -> TRAIN, else CALIB.

Clips
    bona fide    split of its speaker.
    spoof        split of its generator (registry.GENERATORS[...].split). If the spoof imitates a
                 real speaker we hold (a clone target, or a VCTK-VITS voice that is a VCTK56
                 speaker), that speaker's split must equal the generator split; otherwise the
                 clip is dropped. This keeps, e.g., a FINAL speaker's voice out of every
                 training clip, and a TRAIN generator's clones of CALIB speakers out of both.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from .registry import CALIB, FINAL, GENERATORS, TRAIN

VCTK_FINAL, VCTK_CALIB = 30, 10
LIBRI_TRAIN_FRACTION = 0.7
SPEAKER_FILE = Path(__file__).with_name("partitions") / "speakers_v1.json"


def _u(salt: str, spk: str) -> float:
    return int(hashlib.sha256(f"{salt}:{spk}".encode()).hexdigest()[:12], 16) / 16**12


def build_speaker_partition(vctk_ids: list[str], libri_ids: list[str]) -> dict[str, str]:
    """Deterministic: depends only on the speaker id strings."""
    out: dict[str, str] = {}
    ranked = sorted(set(vctk_ids), key=lambda s: _u("kinvox-p5-vctk56", s))
    for i, s in enumerate(ranked):
        out[f"vctk56:{s}"] = FINAL if i < VCTK_FINAL else CALIB if i < VCTK_FINAL + VCTK_CALIB else TRAIN
    for s in sorted(set(libri_ids)):
        out[f"librispeech:{s}"] = TRAIN if _u("kinvox-p5-libri", s) < LIBRI_TRAIN_FRACTION else CALIB
    return out


def load_speaker_partition() -> dict[str, str]:
    return json.loads(SPEAKER_FILE.read_text())["speakers"]


def clip_split(label: str, generator: str | None, speaker_key: str | None, speakers: dict[str, str]) -> str | None:
    """Split for one clip, or None if the clip must not be used anywhere."""
    if label == "bonafide":
        return speakers.get(speaker_key) if speaker_key else None
    g = GENERATORS.get(generator or "")
    if g is None or g.split not in (TRAIN, CALIB, FINAL):
        return None
    if speaker_key is not None and speaker_key in speakers:
        return g.split if speakers[speaker_key] == g.split else None
    return g.split


class LeakageError(AssertionError):
    pass


def check_no_leakage(records: list[dict], allowed_splits: set[str]) -> None:
    """Raise if any record is outside `allowed_splits`, or if a speaker or an architecture family
    appears in more than one split among the records."""
    spk_split: dict[str, str] = {}
    fam_split: dict[str, str] = {}
    for r in records:
        if r["split"] not in allowed_splits:
            raise LeakageError(f"{r['clip_id']} is {r['split']}, allowed {sorted(allowed_splits)}")
        for key, table in ((r.get("speaker"), spk_split), (r.get("architecture_family") if r["label"] == "spoof" else None, fam_split)):
            if key is None:
                continue
            prev = table.setdefault(key, r["split"])
            if prev != r["split"]:
                raise LeakageError(f"{key} appears in both {prev} and {r['split']} (clip {r['clip_id']})")
