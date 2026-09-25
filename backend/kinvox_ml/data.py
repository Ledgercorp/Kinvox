"""Window bank: the exact inputs every Kinvox-CM detector trains and is evaluated on.

For each manifest clip in the requested splits: trim leading/trailing silence (applied to BOTH
classes: the ASVspoof 2019 silence shortcut is a known way for a detector to cheat), cut into
up to 3 windows of 2-4 s, and store V variants per window: variant 0 is clean, variants 1..V-1
are deterministic augmentation chains keyed by (clip_id, window, variant).

Sub-splits (speaker-disjoint inside a split):
    train-fit / train-val    TRAIN speakers by sha256 salt "kinvox-p5-trainval" (15 % val);
                             voice-only synthetic by voice id.
    calib-a / calib-b        CALIB speakers (and voices) by salt "kinvox-p5-calibab", 50 %.
    calib-a is for model selection and error analysis; calib-b is kept for fitting fusion and
    thresholds. Neither is ever used as training data.

Stored as p5_cache/bank_<name>/{audio.npy (float16, N x 64000, zero-padded), lengths.npy, index.jsonl}.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import augment
from .audio import WIN, load, trim_silence, windows
from .registry import BACKEND

CACHE = BACKEND / "p5_cache"


def _u(salt: str, key: str) -> float:
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16**12


def sub_split(rec: dict) -> str:
    key = rec.get("speaker") or rec.get("voice") or rec["clip_id"]
    if rec["split"] == "train":
        return "train-val" if _u("kinvox-p5-trainval", key) < 0.15 else "train-fit"
    if rec["split"] == "calib":
        return "calib-a" if _u("kinvox-p5-calibab", key) < 0.5 else "calib-b"
    return rec["split"]


def build_bank(name: str, records: list[dict], variants: int = 3, max_windows: int = 3, max_ops: int = 3,
               progress_every: int = 200, conditions: list[str] | None = None) -> Path:
    """With `conditions`, each window is stored once per named evaluation condition
    (augment.CONDITIONS) instead of random chains; `variant` then indexes `conditions`."""
    out = CACHE / f"bank_{name}"
    out.mkdir(parents=True, exist_ok=True)
    idx_path = out / "index.jsonl"
    rows: list[dict] = []
    audio: list[np.ndarray] = []
    for i, r in enumerate(records):
        try:
            wav = trim_silence(load(r["path"]))
        except Exception as exc:  # unreadable file: skip, but record it
            rows.append({"clip_id": r["clip_id"], "error": str(exc)[:200]})
            continue
        for w_i, w in enumerate(windows(wav, max_windows=max_windows)):
            for v in range(len(conditions) if conditions else variants):
                if conditions:
                    y, ops = augment.apply_condition(w, conditions[v], f"{r['clip_id']}:{w_i}"), [conditions[v]]
                elif v == 0:
                    y, ops = w, []
                else:
                    chain = augment.sample_chain(f"{r['clip_id']}:{w_i}:{v}", max_ops=max_ops)
                    y, ops = augment.apply(w, chain), chain.ops
                buf = np.zeros(WIN, dtype=np.float16)
                buf[: len(y)] = np.clip(y, -1, 1).astype(np.float16)
                audio.append(buf)
                rows.append({"clip_id": r["clip_id"], "path": r["path"], "window": w_i, "variant": v, "ops": ops, "length": len(y),
                             "condition": conditions[v] if conditions else ("clean" if v == 0 else "augmented"),
                             "label": r["label"], "split": r["split"], "sub_split": sub_split(r), "speaker": r.get("speaker"),
                             "voice": r.get("voice"), "generator": r.get("generator"), "architecture_family": r.get("architecture_family"),
                             "vocoder_family": r.get("vocoder_family"), "kind": r.get("kind"), "source": r.get("source")})
        if progress_every and i % progress_every == 0:
            print(f"  bank {name}: {i}/{len(records)} clips, {len(audio)} windows", flush=True)
    good = [r for r in rows if "error" not in r]
    np.save(out / "audio.npy", np.stack(audio) if audio else np.zeros((0, WIN), np.float16))
    np.save(out / "lengths.npy", np.array([r["length"] for r in good], dtype=np.int32))
    idx_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    meta = {"name": name, "records": len(records), "windows": len(good), "errors": len(rows) - len(good),
            "variants": len(conditions) if conditions else variants, "conditions": conditions,
            "max_windows": max_windows, "max_ops": max_ops, "index_sha256": hashlib.sha256(idx_path.read_bytes()).hexdigest()}
    (out / "bank.json").write_text(json.dumps(meta, indent=1))
    return out


class Bank:
    def __init__(self, name: str):
        self.dir = CACHE / f"bank_{name}"
        self.audio = np.load(self.dir / "audio.npy", mmap_mode="r")
        self.lengths = np.load(self.dir / "lengths.npy")
        self.index = [json.loads(l) for l in (self.dir / "index.jsonl").read_text().splitlines() if l.strip()]
        self.index = [r for r in self.index if "error" not in r]
        self.meta = json.loads((self.dir / "bank.json").read_text())
        assert len(self.index) == len(self.audio) == len(self.lengths), "bank index and arrays disagree"

    def __len__(self) -> int:
        return len(self.index)

    def wav(self, i: int) -> np.ndarray:
        return np.asarray(self.audio[i, : self.lengths[i]], dtype=np.float32)

    def labels(self) -> np.ndarray:
        return np.array([1 if r["label"] == "spoof" else 0 for r in self.index], dtype=np.int64)

    def select(self, **kw) -> np.ndarray:
        """Indices whose index fields equal the given values (value may be a set)."""
        keep = []
        for i, r in enumerate(self.index):
            if all((r.get(k) in v) if isinstance(v, (set, frozenset, list, tuple)) else r.get(k) == v for k, v in kw.items()):
                keep.append(i)
        return np.array(keep, dtype=np.int64)
