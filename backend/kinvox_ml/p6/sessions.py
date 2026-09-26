"""Call-like sessions for streaming evaluation.

    python -m kinvox_ml.p6.sessions dev     # CALIB speakers / CALIB + DEV-EVAL attacks / automation -> p6_cache/sess_dev

A session is one caller and one channel for its whole length (a call does not change codec
between sentences). Genuine: 4-8 trial utterances of one speaker with 0.3-0.8 s pauses (~20-40 s).
Attack: consecutive clone clips of one target (the attacker speaking several lines). Automation:
IVR / voicemail / accessibility lines of one synthetic voice.
Windows: WINDOW_S seconds every HOP_S seconds; each window row keeps session id, time, label,
kind, channel condition. Audio is stored float16 like the banks.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from ..audio import SR, load, trim_silence
from ..registry import BACKEND
from .augment6 import CONDITIONS6, group_of6
from .gen6 import roles
from .manifest6 import load6

CACHE = BACKEND / "p6_cache"
WINDOW_S, HOP_S = 2.0, 1.0


def _h(*a) -> str:
    return hashlib.sha256(":".join(map(str, a)).encode()).hexdigest()


def _cond(key: str) -> str:
    names = sorted(CONDITIONS6)
    return names[int(_h("kinvox-p6-sesscond", key)[:8], 16) % len(names)]


def _concat(paths: list[str], key: str) -> np.ndarray:
    r = np.random.default_rng(int(_h("kinvox-p6-gap", key)[:8], 16))
    parts = []
    for p in paths:
        parts += [trim_silence(load(p)), np.zeros(int(SR * r.uniform(0.3, 0.8)), np.float32)]
    return np.concatenate(parts).astype(np.float32)


CALL_CLIPS = 5          # clips per genuine call
MAX_CALLS_PER_SPEAKER = 6


def dev_sessions(max_genuine: int = 160, max_attack: int = 160, max_auto: int = 40) -> list[dict]:
    """Genuine calls: SEVERAL disjoint calls per speaker, so the false-warning budget is fitted on
    more than a handful of calls. Only 15 CALIB speakers have enough natural (non-constructed)
    speech for a conversational call (6 in calib-a, 9 in calib-b) - a hard ceiling of the Phase 6
    speaker split, so development F1 can never reach the bar's 30-speaker minimum. The authoritative
    false-warning measurement is therefore the final set (CREMA-D + EARS), and the development
    number is reported as fitting evidence only."""
    recs = load6()
    cal = [r for r in recs if r["split"] == "calib" and r["label"] == "bonafide"]
    ro = roles(cal)
    out = []
    for spk in sorted(ro, key=lambda s: _h("kinvox-p6-sess-g", s))[:max_genuine]:
        tr = ro[spk]["trial"]
        for k in range(MAX_CALLS_PER_SPEAKER):
            clips = tr[k * CALL_CLIPS:(k + 1) * CALL_CLIPS]
            if len(clips) < 4:
                break
            out.append({"session": f"g:{spk}:{k}", "label": "bonafide", "kind": "genuine", "speaker": spk, "corpus": clips[0]["corpus"],
                        "paths": [r["path"] for r in clips]})
    by = collections.defaultdict(list)
    for r in recs:
        if r["label"] == "spoof" and r["split"] in ("calib", "dev-eval") and r.get("speaker") and r.get("validated_target_impersonation"):
            by[(r["generator"], r["speaker"])].append(r)
    keys = sorted([k for k, v in by.items() if len(v) >= 2], key=lambda k: _h("kinvox-p6-sess-a", *k))[:max_attack]
    for gen, spk in keys:
        rs = sorted(by[(gen, spk)], key=lambda r: r["clip_id"])[:6]
        out.append({"session": f"a:{gen}:{spk}", "label": "spoof", "kind": "clone-call", "generator": gen, "speaker": spk,
                    "architecture_family": rs[0]["architecture_family"], "split": rs[0]["split"], "paths": [r["path"] for r in rs]})
    auto = collections.defaultdict(list)
    for r in recs:
        if r["label"] == "spoof" and r.get("clip_kind") == "automation":
            auto[r.get("voice") or r["generator"]].append(r)
    for v in sorted(auto, key=lambda v: _h("kinvox-p6-sess-auto", v))[:max_auto]:
        rs = sorted(auto[v], key=lambda r: r["clip_id"])[:5]
        out.append({"session": f"auto:{v}", "label": "spoof", "kind": "automation", "generator": rs[0]["generator"], "voice": v,
                    "paths": [r["path"] for r in rs]})
    return out


def build(name: str, sessions: list[dict], window_s: float = WINDOW_S, hop_s: float = HOP_S) -> Path:
    out = CACHE / f"sess_{name}"
    out.mkdir(parents=True, exist_ok=True)
    W, H = int(window_s * SR), int(hop_s * SR)
    audio, rows = [], []
    for k, s in enumerate(sessions):
        x = _concat(s["paths"], s["session"])
        cond = _cond(s["session"])
        y = CONDITIONS6[cond](x, s["session"])
        for t, start in enumerate(range(0, max(1, len(y) - W + 1), H)):
            w = y[start:start + W]
            buf = np.zeros(W, np.float16)
            buf[: len(w)] = np.clip(w, -1, 1).astype(np.float16)
            audio.append(buf)
            rows.append({"session": s["session"], "t": t, "start_s": round(start / SR, 3), "label": s["label"], "kind": s["kind"],
                         "speaker": s.get("speaker"), "generator": s.get("generator"), "architecture_family": s.get("architecture_family"),
                         "corpus": s.get("corpus"), "condition": cond, "group": group_of6(cond), "length": len(w)})
        if k % 50 == 0:
            print(f"  sessions {name}: {k}/{len(sessions)}, {len(audio)} windows", flush=True)
    np.save(out / "audio.npy", np.stack(audio))
    np.save(out / "lengths.npy", np.array([r["length"] for r in rows], np.int32))
    (out / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / "sessions.json").write_text(json.dumps([{k: v for k, v in s.items() if k != "paths"} | {"n_clips": len(s["paths"])} for s in sessions], indent=1))
    meta = {"name": name, "sessions": len(sessions), "windows": len(rows), "window_s": window_s, "hop_s": hop_s,
            "index_sha256": hashlib.sha256((out / "index.jsonl").read_bytes()).hexdigest()}
    (out / "bank.json").write_text(json.dumps(meta, indent=1))
    print(meta)
    return out


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        build("dev", dev_sessions())
