"""Matched-domain / counterfactual development set.

    python -m kinvox_ml.p6.matched6 jobs      # -> p6_data/matched/jobs.json (FreeVC self-conversions, ttsvenv runner)
    TTS_HOME=/home/user/tts_models/p6 /home/user/ttsvenv/bin/python kinvox_ml/p6/run_coqui6.py p6_data/matched/jobs.json p6_data/matched
    python -m kinvox_ml.p6.matched6 bank      # -> p6_cache/bank_matched (pairs, identical treatment for both members)

Every bona fide TRAIN clip that has >= 2 other clips of its speaker gets a spoof COUNTERPART that
matches it on every nuisance variable the detector could otherwise use:
    corpus / recording domain / construction label   identical (copied from the bona fide clip)
    speaker                                          identical: FreeVC (TRAIN cloning family, validated on
                                                     natural references) re-voices the clip with the SAME
                                                     speaker's other clips as reference
    text and duration                                identical: the source content is the clip itself
    channel augmentation                             identical: the pair shares one chain keyed on the pair id
    silence trimming, peak level, sampling rate      identical: applied in the bank to both members
Corpus/device/channel information therefore carries no label information inside a pair.
kNN-VC is NOT used (it is the CALIB held-out family). Constructed corpora are included but capped at
MAX_CONSTRUCTED_SHARE of the pairs. Nothing here touches CALIB, DEV-EVAL or FINAL speakers.

Labels on the spoof member: synthetic_audio=true, validated_target_impersonation = (the bona fide
corpus is natural: FreeVC passed the capability check only with natural-speech references).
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
from . import provenance
from .augment6 import apply_chain6, sample_chain6
from .bank6 import CACHE6, WIN, sub_split6
from .gen6 import genuine, roles
from .registry6 import CONSTRUCTED_CORPORA, MAX_CONSTRUCTED_SHARE, GENERATORS6, construction

OUT = BACKEND / "p6_data" / "matched"
DEV_CORPORA = ("vctk56", "librispeech", "speech_commands", "audiomnist", "fsdd")
CAP_NATURAL = {"vctk56": 420, "librispeech": 240}
MIN_OTHER_CLIPS = 2


def _h(*a) -> str:
    return hashlib.sha256(":".join(map(str, a)).encode()).hexdigest()


def select_pairs() -> list[dict]:
    """Deterministic choice of bona fide TRAIN clips to pair (natural first, constructed capped)."""
    tr = [r for r in genuine("train") if r["corpus"] in DEV_CORPORA and r.get("kind") not in ("enroll",)]
    ro = roles([r for r in genuine("train") if r["corpus"] in DEV_CORPORA])
    by_c = collections.defaultdict(list)
    for r in tr:
        others = [x for x in ro[r["speaker"]]["enrol"] + ro[r["speaker"]]["ref"] if x["clip_id"] != r["clip_id"]]
        if len(others) >= MIN_OTHER_CLIPS:
            by_c[r["corpus"]].append((r, others[:3]))
    pairs = []
    for c in ("vctk56", "librispeech"):
        rs = sorted(by_c[c], key=lambda t: _h("kinvox-p6-matched", t[0]["clip_id"]))[: CAP_NATURAL[c]]
        pairs += rs
    n_nat = len(pairs)
    n_con = int(MAX_CONSTRUCTED_SHARE / (1 - MAX_CONSTRUCTED_SHARE) * n_nat)
    con = [t for c in sorted(CONSTRUCTED_CORPORA) for t in by_c[c]]
    con = sorted(con, key=lambda t: _h("kinvox-p6-matched-con", t[0]["clip_id"]))[:n_con]
    pairs += con
    return [{"pair_id": _h("kinvox-p6-pair", r["clip_id"])[:16], "bonafide": r, "references": refs} for r, refs in pairs]


def jobs() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    js = []
    for p in select_pairs():
        r = p["bonafide"]
        g = GENERATORS6["freevc"]
        js.append({"kind": "freevc", "generator": "freevc", "source": r["path"], "references": [x["path"] for x in p["references"]],
                   "file": f"{r['corpus']}/{p['pair_id']}.wav", "pair_id": p["pair_id"], "bonafide_clip_id": r["clip_id"], "speaker": r["speaker"],
                   "corpus": r["corpus"], "target_corpus": r["corpus"], "content_corpus": r["corpus"], "domain": r.get("domain"), "style": r.get("style"),
                   "construction": construction(r["corpus"]), "clip_kind": "matched-self-conversion", "synthetic_audio": True,
                   "validated_target_impersonation": construction(r["corpus"]) == "natural-utterance",
                   "architecture_family": g.architecture_family, "vocoder_family": g.vocoder_family,
                   "provenance": provenance.derivative([g.provenance, r["corpus"]]), "split": "train"})
    (OUT / "jobs.json").write_text(json.dumps(js, indent=1))
    (OUT / "pairs.json").write_text(json.dumps([{"pair_id": p["pair_id"], "bonafide_clip_id": p["bonafide"]["clip_id"], "speaker": p["bonafide"]["speaker"],
                                                  "corpus": p["bonafide"]["corpus"], "references": [x["clip_id"] for x in p["references"]]}
                                                 for p in select_pairs()], indent=1))
    print(len(js), "jobs", collections.Counter(j["corpus"] for j in js))
    return OUT / "jobs.json"


def _norm(w: np.ndarray) -> np.ndarray:
    w = trim_silence(w)
    return w / (float(np.max(np.abs(w))) or 1.0) * 0.9


def build_bank(progress_every: int = 200) -> Path:
    meta = {json.loads(l)["pair_id"]: json.loads(l) for l in (OUT / "freevc" / "meta.jsonl").read_text().splitlines() if l.strip()}
    pairs = [p for p in select_pairs() if p["pair_id"] in meta]
    out = CACHE6 / "bank_matched"
    out.mkdir(parents=True, exist_ok=True)
    audio, rows = [], []
    for i, p in enumerate(pairs):
        r, m = p["bonafide"], meta[p["pair_id"]]
        try:
            wb = windows(_norm(load(r["path"])), max_windows=1)
            ws = windows(_norm(load(str(OUT / "freevc" / m["file"]))), max_windows=1)
        except Exception as exc:
            rows.append({"clip_id": r["clip_id"], "error": str(exc)[:200]})
            continue
        if not wb or not ws:
            continue
        key = f"pair:{p['pair_id']}"
        chain = sample_chain6(key)
        sub = sub_split6(r)
        common = {"pair_id": p["pair_id"], "corpus": r["corpus"], "domain": r.get("domain"), "construction": construction(r["corpus"]),
                  "speaker": r["speaker"], "split": "train", "sub_split": sub, "style": r.get("style"), "segment": None, "room": None, "mic": None}
        for cond, ops in (("clean", []), ("aug1", chain)):
            for label, w, extra in (("bonafide", wb[0], {"clip_id": r["clip_id"], "path": r["path"], "generator": None, "architecture_family": None,
                                                         "vocoder_family": None, "clip_kind": r.get("kind") or "bonafide", "cloning": None,
                                                         "synthetic_audio": False, "validated_target_impersonation": None,
                                                         "commercial_safe": r.get("commercial_safe"), "voice": None, "target_corpus": None}),
                                    ("spoof", ws[0], {"clip_id": f"m:{p['pair_id']}", "path": str(OUT / "freevc" / m["file"]), "generator": "freevc",
                                                      "architecture_family": m["architecture_family"], "vocoder_family": m["vocoder_family"],
                                                      "clip_kind": m["clip_kind"], "cloning": True, "synthetic_audio": True,
                                                      "validated_target_impersonation": m["validated_target_impersonation"],
                                                      "commercial_safe": m["provenance"]["commercial_safe"], "voice": None, "target_corpus": r["corpus"]})):
                y = w if cond == "clean" else apply_chain6(w, ops, key)
                buf = np.zeros(WIN, np.float16)
                buf[: min(len(y), WIN)] = np.clip(y, -1, 1)[:WIN].astype(np.float16)
                audio.append(buf)
                rows.append({**common, **extra, "label": label, "condition": cond, "group": "clean" if cond == "clean" else "augmented",
                             "ops": ops, "length": int(min(len(y), WIN))})
        if progress_every and i % progress_every == 0:
            print(f"  matched bank: {i}/{len(pairs)} pairs, {len(audio)} windows", flush=True)
    good = [r for r in rows if "error" not in r]
    np.save(out / "audio.npy", np.stack(audio))
    np.save(out / "lengths.npy", np.array([r["length"] for r in good], np.int32))
    (out / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    info = {"name": "matched", "pairs": len(pairs), "windows": len(good), "errors": len(rows) - len(good),
            "index_sha256": hashlib.sha256((out / "index.jsonl").read_bytes()).hexdigest(),
            "by_corpus": dict(collections.Counter(p["bonafide"]["corpus"] for p in pairs))}
    (out / "bank.json").write_text(json.dumps(info, indent=1))
    print(info, flush=True)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "jobs":
        print(jobs())
    elif sys.argv[1] == "bank":
        print(build_bank())
