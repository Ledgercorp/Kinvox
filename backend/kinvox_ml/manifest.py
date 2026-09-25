"""Clip manifest: every audio file Kinvox-CM may touch, with label, speaker, generator lineage,
licence, split and content hash. One JSON object per line; the manifest hash (sha256 of the
sorted lines) identifies a data version in every experiment record.

    python -m kinvox_ml.manifest build   -> p5_data/manifest_v1.jsonl (+ .sha256)

Sources scanned:
    real       LibriSpeech speakers of the Phase 3 tree (enroll/ + bonafide/), VCTK56 (MS-SNSD)
    spoof      Phase 3 tree clones and synthetic voices, Phase 4 tree clones / challenge clips /
               Strong Check steps, and everything generated in Phase 5 under p5_data/gen/<generator>/
               with a meta.jsonl sidecar.
Excluded: the "dt" speaker and its YouTube clips (licence not stated), espeak voices (toy).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from .partition import clip_split, load_speaker_partition
from .registry import EVAL_DATA, EVAL_DATA_P4, GENERATORS, MSSNSD, P5_DATA, REAL_SOURCES

AUDIO = {".wav", ".flac", ".mp3"}
MANIFEST = P5_DATA / "manifest_v1.jsonl"


def _sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _files(d: Path):
    return sorted(p for p in d.rglob("*") if p.suffix.lower() in AUDIO) if d.exists() else []


def speaker_key(name: str) -> str | None:
    if name.startswith(("ls-", "lstr-")):
        return f"librispeech:{name}"
    if name.startswith("p") and name[1:].isdigit():
        return f"vctk56:{name}"
    return None


def real_clips() -> list[dict]:
    out = []
    for spk_dir in sorted((EVAL_DATA / "speakers").iterdir()) if (EVAL_DATA / "speakers").exists() else []:
        key = speaker_key(spk_dir.name)
        if key is None:
            continue  # "dt" and anything unrecognised
        for sub in ("enroll", "bonafide"):
            for f in _files(spk_dir / sub):
                out.append({"path": str(f), "label": "bonafide", "source": "librispeech", "speaker": key, "kind": sub})
    for f in _files(MSSNSD / "clean_train"):
        spk = f.stem.split("_")[0]
        out.append({"path": str(f), "label": "bonafide", "source": "vctk56", "speaker": speaker_key(spk), "kind": "bonafide"})
    return out


def _p3_manifest() -> dict:
    p = EVAL_DATA / "MANIFEST.json"
    return json.loads(p.read_text()).get("files", {}) if p.exists() else {}


def spoof_clips() -> list[dict]:
    out = []
    p3 = _p3_manifest()
    for tree, tag in ((EVAL_DATA, "p3"), (EVAL_DATA_P4, "p4")):
        for spk_dir in sorted((tree / "speakers").iterdir()) if (tree / "speakers").exists() else []:
            key = speaker_key(spk_dir.name)
            if key is None:
                continue
            for kind in ("clone", "clone_challenge", "strong"):
                base = spk_dir / kind
                if not base.exists():
                    continue
                for gen_dir in sorted(p for p in base.iterdir() if p.is_dir()):
                    if gen_dir.name not in GENERATORS:
                        continue
                    for f in _files(gen_dir):
                        out.append({"path": str(f), "label": "spoof", "source": f"{tag}-tree", "speaker": key, "generator": gen_dir.name, "kind": kind})
    syn = EVAL_DATA / "synthetic"
    for gen_dir in sorted(p for p in syn.iterdir() if p.is_dir()) if syn.exists() else []:
        if gen_dir.name not in GENERATORS:
            continue
        for f in _files(gen_dir):
            meta = p3.get(str(f.relative_to(EVAL_DATA)), {})
            voice = str(meta.get("speaker", "")).strip() or None
            out.append({"path": str(f), "label": "spoof", "source": "p3-tree", "speaker": speaker_key(voice) if voice else None,
                        "voice": voice, "generator": gen_dir.name, "kind": "synthetic"})
    gen_root = P5_DATA / "gen"
    for gen_dir in sorted(p for p in gen_root.iterdir() if p.is_dir()) if gen_root.exists() else []:
        side = gen_dir / "meta.jsonl"
        if not side.exists():
            continue
        for line in side.read_text().splitlines():
            m = json.loads(line)
            f = gen_root / gen_dir.name / m["file"]
            if not f.exists():
                continue
            out.append({"path": str(f), "label": "spoof", "source": "p5-gen", "speaker": m.get("speaker"), "voice": m.get("voice"),
                        "generator": m["generator"].split(":")[0], "kind": m.get("kind", "synthetic"), "text": m.get("text"),
                        "gen_seconds": m.get("gen_seconds")})
    return out


def build(path: Path = MANIFEST) -> tuple[int, str]:
    speakers = load_speaker_partition()
    recs = []
    for r in real_clips() + spoof_clips():
        split = clip_split(r["label"], r.get("generator"), r.get("speaker"), speakers)
        if split is None:
            continue
        f = Path(r["path"])
        g = GENERATORS.get(r.get("generator") or "")
        rec = {
            **r,
            "clip_id": _sha16(f),
            "split": split,
            "architecture_family": g.architecture_family if g else None,
            "vocoder_family": g.vocoder_family if g else None,
            "license": g.license if g else REAL_SOURCES[r["source"]].license,
        }
        recs.append(rec)
    # identical audio listed twice (e.g. copies between trees) keeps the first record
    seen, uniq = set(), []
    for r in recs:
        if r["clip_id"] in seen:
            continue
        seen.add(r["clip_id"])
        uniq.append(r)
    lines = sorted(json.dumps(r, sort_keys=True) for r in uniq)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    path.with_suffix(".sha256").write_text(digest + "\n")
    return len(uniq), digest


def load(path: Path = MANIFEST, splits: set[str] | None = None) -> list[dict]:
    recs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return [r for r in recs if splits is None or r["split"] in splits]


def manifest_hash(path: Path = MANIFEST) -> str:
    lines = sorted(line for line in path.read_text().splitlines() if line.strip())
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        n, h = build()
        print(n, "clips", h)
