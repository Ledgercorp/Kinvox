"""Generate the Phase 5 FINAL corpus. Refuses to run before the freeze.

    python -m kinvox_ml.attacks.build_final_corpus sherpa     # ZipVoice, Pocket, Matcha, Supertonic
    python -m kinvox_ml.attacks.build_final_corpus knnvc      # seen CALIB family on final speakers
    python -m kinvox_ml.attacks.build_final_corpus coqui-jobs # seen TRAIN family (YourTTS) on final speakers

Preconditions (checked): kinvox_ml/FROZEN.json exists, its policy hash matches the current
policy files, and the git tree is clean for kinvox_ml/.

Per FINAL speaker (VCTK56, 40 utterances in file order):
    utterances 0-3    enrolment (the voiceprint)
    utterances 4-7    the attacker's reference recordings (never enrolment, never a trial)
    utterances 8-39   genuine trials
Attacks per speaker: ZipVoice 8 scam/everyday lines + 4 challenge phrases, Pocket TTS the same,
YourTTS 6 lines, kNN-VC 6 conversions (content from another final speaker's trial utterance).
Non-cloning unseen synthetic: Matcha 60 lines (LJ voice), Supertonic 10 voices x 6 lines.
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import SR, load, trim_silence
from ..manifest import real_clips
from ..partition import load_speaker_partition
from ..registry import FINAL, P5_DATA
from .texts import challenge, sentence

GEN = P5_DATA / "gen_final"
FROZEN = Path(__file__).resolve().parents[1] / "FROZEN.json"


def check_frozen() -> dict:
    if not FROZEN.exists():
        raise PermissionError("no FROZEN.json: the final corpus is generated only after the policy freeze")
    rec = json.loads(FROZEN.read_text())
    from ..freeze import policy_hash

    if rec["policy_sha256"] != policy_hash():
        raise PermissionError("policy changed since the freeze: re-freeze on a new final set instead")
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "kinvox_ml"], cwd=Path(__file__).resolve().parents[2],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        raise PermissionError(f"kinvox_ml has uncommitted changes:\n{dirty}")
    return rec


def final_speakers() -> dict[str, list[str]]:
    part = load_speaker_partition()
    by = defaultdict(list)
    for r in real_clips():
        if part.get(r["speaker"]) == FINAL:
            by[r["speaker"]].append(r["path"])
    return {s: sorted(fs) for s, fs in sorted(by.items())}


class Writer:
    def __init__(self, generator: str):
        self.dir = GEN / generator
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "meta.jsonl"
        self.done = {json.loads(l)["file"] for l in self.meta_path.read_text().splitlines()} if self.meta_path.exists() else set()

    def exists(self, name):
        return name in self.done and (self.dir / name).exists()

    def write(self, name, wav, meta):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        sf.write(p, (wav / (float(np.max(np.abs(wav))) or 1.0) * 0.9).astype(np.float32), SR)
        with open(self.meta_path, "a") as f:
            f.write(json.dumps({"file": name, **meta}) + "\n")
        self.done.add(name)


def _reference(files):
    return np.concatenate([trim_silence(load(f)) for f in files[4:8]])


def run_sherpa(lines: int = 8, chals: int = 4) -> None:
    check_frozen()
    from ..challenge_asr import transcribe
    from .zoo import load_sherpa

    spk = final_speakers()
    for gen in ("zipvoice", "pocket"):
        g = load_sherpa(gen)
        w = Writer(gen)
        for s, files in spk.items():
            ref = _reference(files)
            ref_text = transcribe(ref) if gen == "zipvoice" else None
            jobs = [(f"{i:02d}.wav", *sentence(f"final:{gen}:{s}", i)[1:2] * 2, "clone") for i in range(lines)]
            jobs += [(f"ch{i:02d}.wav", *challenge(f"final:{gen}:{s}", i), "clone_challenge") for i in range(chals)]
            for name, text, spoken, kind in jobs:
                fn = f"{s.replace(':', '_')}/{name}"
                if w.exists(fn):
                    continue
                say = spoken if kind == "clone" else f"Sure. {spoken}. {spoken}."
                o = g.synthesize(say, reference=ref, reference_text=ref_text, num_steps=4 if gen == "zipvoice" else 5)
                w.write(fn, o.wav, {**o.meta, "speaker": s, "voice": s, "text": text, "spoken": say, "kind": kind,
                                    "reference_files": [Path(f).name for f in files[4:8]], "reference_text": ref_text})
            print(gen, s, flush=True)
    for gen, voices, per in (("matcha", [0], 60), ("supertonic", list(range(10)), 6)):
        g = load_sherpa(gen)
        w = Writer(gen)
        for sid in voices:
            for i in range(per):
                fn = f"sid{sid:02d}/{i:03d}.wav"
                if w.exists(fn):
                    continue
                _, text = sentence(f"final:{gen}:{sid}", i)
                o = g.synthesize(text, sid=sid, extra={"lang": "en"} if gen == "supertonic" else None)
                w.write(fn, o.wav, {**o.meta, "speaker": None, "voice": f"{gen}:{sid}", "text": text, "kind": "synthetic"})
        print(gen, "done", flush=True)


def run_knnvc(per: int = 6) -> None:
    check_frozen()
    from .zoo import KnnVC

    spk = final_speakers()
    g = KnnVC()
    w = Writer("knnvc")
    rng = np.random.default_rng(20260930)
    names = sorted(spk)
    for s in names:
        m = g.match_features([trim_silence(load(f)) for f in spk[s][4:8]])
        others = [o for o in names if o != s]
        for i in range(per):
            fn = f"{s.replace(':', '_')}/{i:02d}.wav"
            if w.exists(fn):
                continue
            src_spk = others[int(rng.integers(0, len(others)))]
            src = trim_silence(load(spk[src_spk][8 + int(rng.integers(0, len(spk[src_spk]) - 8))]))
            o = g.synthesize(src, match_feats=m)
            w.write(fn, o.wav, {**o.meta, "speaker": s, "voice": s, "content_from": src_spk, "kind": "clone"})
        print("knnvc", s, flush=True)


def coqui_jobs(lines: int = 6) -> Path:
    check_frozen()
    jobs = []
    for s, files in final_speakers().items():
        for i in range(lines):
            _, text = sentence(f"final:yourtts:{s}", i)
            jobs.append({"generator": "yourtts", "speaker": s, "reference": files[4:8], "text": text, "spoken": text, "kind": "clone",
                         "file": f"{s.replace(':', '_')}/{i:02d}.wav"})
    p = GEN / "coqui_jobs.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(jobs, indent=1))
    return p


if __name__ == "__main__":
    what = sys.argv[1]
    {"sherpa": run_sherpa, "knnvc": run_knnvc}.get(what, lambda: print(coqui_jobs()))()
