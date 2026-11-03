"""Phase 6 development manifest: genuine (corpus-labelled) + every development spoof source.

    python -m kinvox_ml.p6.manifest6 build   -> p6_data/manifest6.jsonl (+ .sha256)

Spoof sources: Phase 6 generation (p6_data/gen), Phase 5 development generation (p5_data/gen),
the Phase 5 FINAL corpus (now development information), Phase 3/4 trees (via the Phase 5
collector, read-only). Phase 6 FINAL families are refused outright.

Split of a spoof clip
    role(generator) in {train, train-research, calib, dev-eval}; target speaker split in {train, calib} (None for non-target voices)
    cloning clip of speaker S by generator G:  split = G.role if S's split matches (train-research needs a train speaker),
                                               otherwise dev-eval (diagnostics only)
    non-target synthetic:                      split = G.role
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

from ..manifest import spoof_clips as p5_spoof_clips
from ..registry import P5_DATA
from . import provenance
from .genuine import OUT
from .registry6 import CALIB, DEV_EVAL, FINAL, GENERATORS6, TRAIN, TRAIN_RESEARCH, speaker_split

MANIFEST6 = OUT / "manifest6.jsonl"
P5_TO_P6 = {"piper": "piper", "kokoro": "kokoro", "kitten": "kitten", "softvc": "softvc", "knnvc": "knnvc", "yourtts": "yourtts",
            "freevc": "freevc", "tortoise": "tortoise", "vctk_vits": "vctk_vits", "lj_vits": "lj_vits", "zipvoice": "zipvoice",
            "pocket": "pocket", "matcha": "matcha", "supertonic": "supertonic"}


def _sha16(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16]


def _speaker_p6(key: str | None, libri_p5: dict) -> tuple[str | None, str | None]:
    """Phase 5 / Phase 6 speaker key -> (phase-6 speaker key, split)."""
    if not key:
        return None, None
    corpus, spk = key.split(":", 1)
    if corpus not in ("vctk56", "librispeech", "speech_commands", "audiomnist", "fsdd"):
        return key, None
    return key, speaker_split(corpus, spk, libri_p5)


def _split(gen: str, target_split: str | None, cloning: bool) -> str:
    g = GENERATORS6[gen]
    if g.split == FINAL:
        raise PermissionError(f"{gen} is a Phase 6 FINAL family")
    if g.split == DEV_EVAL:
        return DEV_EVAL
    if not cloning or target_split is None:
        return g.split
    need = TRAIN if g.split in (TRAIN, TRAIN_RESEARCH) else CALIB
    return g.split if target_split == need else DEV_EVAL


def validated_impersonation(generator: str, target_corpus: str | None, speaker: str | None) -> bool:
    """A spoof clip counts as a target-speaker clone only if its generator passed the capability
    check (registry6.CAPABILITY) with the kind of reference it was given: FreeVC only with natural-
    speech references (its constructed-reference outputs are synthetic audio, not validated clones)."""
    from .registry6 import CAPABILITY, construction

    if speaker is None or CAPABILITY.get(generator, ("",))[0] != "reference-conversion-validated":
        return False
    tc = target_corpus or speaker.split(":")[0]
    return construction(tc) != "constructed-isolated-clips" if generator == "freevc" else True


def spoof_records(libri_p5: dict) -> list[dict]:
    out = []
    # Phase 3/4 trees + Phase 5 development generation (read-only Phase 5 collector)
    for r in p5_spoof_clips():
        gen = P5_TO_P6.get(r.get("generator") or "")
        if gen is None:
            continue
        spk, ts = _speaker_p6(r.get("speaker"), libri_p5)
        cloning = r.get("kind") in ("clone", "clone_challenge", "strong")
        out.append({**r, "generator": gen, "speaker": spk, "target_split": ts, "clip_kind": "clone" if cloning else "tts",
                    "origin": f"phase5-dev:{r.get('source')}", "split": _split(gen, ts, cloning and spk is not None)})
    # Phase 5 FINAL corpus (development information from Phase 6 on)
    for d in sorted((P5_DATA / "gen_final").iterdir()) if (P5_DATA / "gen_final").exists() else []:
        side = d / "meta.jsonl"
        if not side.exists():
            continue
        for line in side.read_text().splitlines():
            m = json.loads(line)
            gen = P5_TO_P6.get(m["generator"].split(":")[0])
            if gen is None:
                continue
            spk, ts = _speaker_p6(m.get("speaker"), libri_p5)
            cloning = m.get("kind") in ("clone", "clone_challenge")
            out.append({"path": str(d / m["file"]), "label": "spoof", "generator": gen, "speaker": spk, "target_split": ts,
                        "voice": m.get("voice"), "kind": m.get("kind"), "clip_kind": "clone" if cloning else "tts", "text": m.get("text"),
                        "gen_seconds": m.get("gen_seconds"), "origin": "phase5-final (development information)",
                        "split": _split(gen, ts, cloning and spk is not None)})
    # Phase 6 development generation
    for d in sorted((OUT / "gen").iterdir()) if (OUT / "gen").exists() else []:
        side = d / "meta.jsonl"
        if not d.is_dir() or not side.exists():
            continue
        for line in side.read_text().splitlines():
            m = json.loads(line)
            gen = m["generator"].split(":")[0]
            if gen not in GENERATORS6:
                continue
            spk, ts = _speaker_p6(m.get("speaker"), libri_p5)
            cloning = m.get("clip_kind") == "clone"
            out.append({"path": str(d / m["file"]), "label": "spoof", "generator": gen, "speaker": spk, "target_split": ts,
                        "voice": m.get("voice"), "kind": m.get("clip_kind"), "clip_kind": m.get("clip_kind"), "text": m.get("text"),
                        "content_corpus": m.get("content_corpus"), "target_corpus": m.get("target_corpus"), "gen_seconds": m.get("gen_seconds"),
                        "origin": "phase6-dev", "split": _split(gen, ts, cloning and spk is not None)})
    recs = []
    for r in out:
        p = Path(r["path"])
        if not p.exists():
            continue
        g = GENERATORS6[r["generator"]]
        inputs = [g.provenance, "kinvox_text"]
        for c in (r.get("target_corpus"), r.get("content_corpus"), (r.get("speaker") or "").split(":")[0] or None):
            if c:
                inputs.append(c)
        prov = provenance.derivative(inputs)
        recs.append({**r, "clip_id": _sha16(p), "architecture_family": g.architecture_family, "vocoder_family": g.vocoder_family,
                     "cloning": g.cloning, "corpus": "synthetic", "commercial_safe": prov["commercial_safe"], "provenance_blocking": prov["blocking"],
                     "synthetic_audio": True, "validated_target_impersonation": validated_impersonation(r["generator"], r.get("target_corpus"), r.get("speaker"))})
    return recs


def build() -> tuple[int, str]:
    libri_p5 = json.loads((Path(__file__).resolve().parents[1] / "partitions" / "speakers_v1.json").read_text())["speakers"]
    gen = [json.loads(l) for l in (OUT / "genuine.jsonl").read_text().splitlines() if l.strip()]
    recs = gen + spoof_records(libri_p5)
    seen, uniq = set(), []
    for r in recs:
        if r["clip_id"] in seen:
            continue
        seen.add(r["clip_id"])
        uniq.append(r)
    lines = sorted(json.dumps(r, sort_keys=True) for r in uniq)
    MANIFEST6.write_text("\n".join(lines) + "\n")
    digest = hashlib.sha256("\n".join(lines).encode()).hexdigest()
    MANIFEST6.with_suffix(".sha256").write_text(digest + "\n")
    c = collections.Counter((r["split"], r["label"], r.get("commercial_safe")) for r in uniq)
    for k, v in sorted(c.items(), key=lambda kv: tuple(map(str, kv[0]))):
        print(k, v)
    return len(uniq), digest


def load6(splits: set[str] | None = None) -> list[dict]:
    recs = [json.loads(l) for l in MANIFEST6.read_text().splitlines() if l.strip()]
    return [r for r in recs if splits is None or r["split"] in splits]


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        print(build())
