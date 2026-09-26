"""Phase 6 window banks (corpus-labelled, corpus-balanced).

    python -m kinvox_ml.p6.bank6 train | calib | deveval | replay

train    split=train (commercial-safe) + train-research (flagged), 1 window per clip, clean + 1 random chain
calib    split=calib, 1 window per clip, clean + 3 named conditions (one per other channel group)
deveval  split=dev-eval (Phase 5 FINAL families, research families on non-matching speakers), clean + 1
replay   VOiCES replay-dev physical replays + their clean sources, clean only

Corpus balance: at most CAP genuine clips per corpus per bank, chosen deterministically, so no
corpus dominates the bona fide class. Every row keeps corpus, domain, split, sub_split,
generator lineage, channel condition and commercial_safe.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from ..audio import load, trim_silence, windows
from ..registry import BACKEND
from .augment6 import CONDITIONS6, apply_chain6, conditions_for, group_of6, sample_chain6
from .manifest6 import load6
from .registry6 import construction

CACHE6 = BACKEND / "p6_cache"
WIN = 64000
CAP = {"train": 600, "calib": 400, "deveval": 300, "replay": 400}


def _u(salt, key) -> float:
    return int(hashlib.sha256(f"{salt}:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def sub_split6(r: dict) -> str:
    key = r.get("speaker") or r.get("voice") or r["clip_id"]
    if r["split"] in ("train", "train-research"):
        return "train-val" if _u("kinvox-p6-trainval", key) < 0.15 else "train-fit"
    if r["split"] == "calib":
        return "calib-a" if _u("kinvox-p6-calibab", key) < 0.5 else "calib-b"
    return r["split"]


def select(name: str, recs: list[dict]) -> list[dict]:
    want = {"train": {"train", "train-research"}, "calib": {"calib"}, "deveval": {"dev-eval"}, "replay": {"replay-dev"}}[name]
    sel = [r for r in recs if r["split"] in want]
    if name == "replay":
        segs = {r["segment"] for r in sel}
        src = [r for r in recs if r.get("kind") == "voices-source" and r.get("segment") in segs]
        sel = sel + [dict(r, split="replay-dev") for r in src]
    by = collections.defaultdict(list)
    for r in sel:
        by[(r["label"], r.get("corpus"))].append(r)
    out = []
    for (label, corpus), rs in sorted(by.items(), key=lambda kv: tuple(map(str, kv[0]))):
        rs = sorted(rs, key=lambda r: _u(f"kinvox-p6-cap-{name}", r["clip_id"]))
        out += rs[: CAP[name]] if label == "bonafide" else rs
    return out


def build(name: str, recs: list[dict] | None = None, progress_every: int = 250) -> Path:
    recs = select(name, recs if recs is not None else load6())
    out = CACHE6 / f"bank_{name}"
    out.mkdir(parents=True, exist_ok=True)
    audio, rows = [], []
    for i, r in enumerate(recs):
        try:
            wav = trim_silence(load(r["path"]))
        except Exception as exc:
            rows.append({"clip_id": r["clip_id"], "error": str(exc)[:200]})
            continue
        ws = windows(wav, max_windows=1)
        if not ws:
            continue
        w = ws[0]
        key = f"{r['clip_id']}:0"
        if name == "train":
            variants = [("clean", [], w), *[(f"aug{v}", sample_chain6(f"{key}:{v}"), None) for v in (1,)]]
        elif name == "calib":
            variants = [(c, [c], None) for c in conditions_for(key, 4)]
        elif name == "deveval":
            variants = [(c, [c], None) for c in conditions_for(key, 2)]
        else:
            variants = [("clean", [], w)]
        for cond, ops, y in variants:
            if y is None:
                y = CONDITIONS6[cond](w, key) if cond in CONDITIONS6 else apply_chain6(w, ops, key)
            buf = np.zeros(WIN, np.float16)
            buf[: len(y)] = np.clip(y, -1, 1)[:WIN].astype(np.float16)
            audio.append(buf)
            rows.append({"clip_id": r["clip_id"], "path": r["path"], "length": int(min(len(y), WIN)), "condition": cond,
                         "group": group_of6(cond) if name != "train" else ("clean" if cond == "clean" else "augmented"), "ops": ops,
                         "label": r["label"], "split": r["split"], "sub_split": sub_split6(r), "corpus": r.get("corpus"),
                         "domain": r.get("domain"), "speaker": r.get("speaker"), "voice": r.get("voice"), "generator": r.get("generator"),
                         "architecture_family": r.get("architecture_family"), "vocoder_family": r.get("vocoder_family"),
                         "clip_kind": r.get("clip_kind") or r.get("kind"), "cloning": r.get("cloning"), "commercial_safe": r.get("commercial_safe"),
                         "synthetic_audio": r.get("synthetic_audio", r["label"] != "bonafide"), "validated_target_impersonation": r.get("validated_target_impersonation"),
                         "construction": construction(r.get("corpus")) if r["label"] == "bonafide" else None, "target_corpus": r.get("target_corpus"),
                         "segment": r.get("segment"), "room": r.get("room"), "mic": r.get("mic"), "style": r.get("style")})
        if progress_every and i % progress_every == 0:
            print(f"  bank6 {name}: {i}/{len(recs)} clips, {len(audio)} windows", flush=True)
    good = [r for r in rows if "error" not in r]
    np.save(out / "audio.npy", np.stack(audio) if audio else np.zeros((0, WIN), np.float16))
    np.save(out / "lengths.npy", np.array([r["length"] for r in good], np.int32))
    (out / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    meta = {"name": name, "records": len(recs), "windows": len(good), "errors": len(rows) - len(good),
            "index_sha256": hashlib.sha256((out / "index.jsonl").read_bytes()).hexdigest(), "cap": CAP[name]}
    (out / "bank.json").write_text(json.dumps(meta, indent=1))
    print(name, meta, flush=True)
    return out


class Bank6:
    """Same interface as kinvox_ml.data.Bank, for Phase 6 banks."""

    def __init__(self, name: str):
        self.dir = CACHE6 / (name if name.startswith("sess_") else f"bank_{name}")
        self.audio = np.load(self.dir / "audio.npy", mmap_mode="r") if (self.dir / "audio.npy").exists() else None
        self.lengths = np.load(self.dir / "lengths.npy")
        self.index = [json.loads(l) for l in (self.dir / "index.jsonl").read_text().splitlines() if l.strip()]
        self.index = [r for r in self.index if "error" not in r]
        self.meta = json.loads((self.dir / "bank.json").read_text())
        self.meta.setdefault("variants", 2)
        self.meta.setdefault("max_ops", 3)

    def __len__(self):
        return len(self.index)

    def wav(self, i: int) -> np.ndarray:
        return np.asarray(self.audio[i, : self.lengths[i]], dtype=np.float32)

    def labels(self) -> np.ndarray:
        return np.array([0 if r["label"] == "bonafide" else 1 for r in self.index], dtype=np.int64)

    def select(self, **kw) -> np.ndarray:
        keep = []
        for i, r in enumerate(self.index):
            if all((r.get(k) in v) if isinstance(v, (set, frozenset, list, tuple)) else r.get(k) == v for k, v in kw.items()):
                keep.append(i)
        return np.array(keep, dtype=np.int64)


def relabel(name: str) -> dict:
    """Backfill metadata-only fields (validated_target_impersonation, synthetic_audio, construction,
    target_corpus) on an existing bank index from the current manifest, by clip_id. Row order and
    the feature arrays are untouched; bank.json records the previous index hash."""
    recs = {r["clip_id"]: r for r in load6()}
    d = CACHE6 / f"bank_{name}"
    rows = [json.loads(l) for l in (d / "index.jsonl").read_text().splitlines() if l.strip()]
    changed = 0
    for r in rows:
        m = recs.get(r.get("clip_id"))
        if m is None or "error" in r:
            continue
        new = {"synthetic_audio": m.get("synthetic_audio", r["label"] != "bonafide"), "validated_target_impersonation": m.get("validated_target_impersonation"),
               "construction": construction(m.get("corpus")) if r["label"] == "bonafide" else None, "target_corpus": m.get("target_corpus")}
        if any(r.get(k) != v for k, v in new.items()):
            r.update(new)
            changed += 1
    (d / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    meta = json.loads((d / "bank.json").read_text())
    meta["index_sha256_before_relabel"] = meta.get("index_sha256")
    meta["index_sha256"] = hashlib.sha256((d / "index.jsonl").read_bytes()).hexdigest()
    meta["relabelled"] = "validated_target_impersonation/synthetic_audio/construction/target_corpus backfilled from manifest (metadata only)"
    (d / "bank.json").write_text(json.dumps(meta, indent=1))
    out = {"bank": name, "rows": len(rows), "changed": changed, "validated_clones": sum(1 for r in rows if r.get("validated_target_impersonation"))}
    print(out, flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "relabel":
        for n in sys.argv[2:]:
            relabel(n)
    else:
        for n in sys.argv[1:]:
            build(n)
