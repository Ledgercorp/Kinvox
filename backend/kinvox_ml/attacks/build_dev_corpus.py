"""Generate the Phase 5 DEVELOPMENT corpus (TRAIN and CALIB generator families only).

    python -m kinvox_ml.attacks.build_dev_corpus sherpa     # Piper, Kokoro, Kitten
    python -m kinvox_ml.attacks.build_dev_corpus softvc     # Soft-VC (train speakers' content -> LJ voice)
    python -m kinvox_ml.attacks.build_dev_corpus knnvc      # kNN-VC clones of CALIB speakers
    python -m kinvox_ml.attacks.build_dev_corpus coqui-jobs # job list for the Coqui TTS environment

FINAL generators (ZipVoice, Pocket, Matcha, Supertonic) are refused here: they run only after
the policy freeze (kinvox_ml/attacks/build_final_corpus.py).

Output: p5_data/gen/<generator>/<file>.wav plus p5_data/gen/<generator>/meta.jsonl, one line
per file with text, target speaker (if a clone), voice, kind and generation timing.
Idempotent: existing files are skipped.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import SR, load, trim_silence
from ..manifest import real_clips
from ..partition import load_speaker_partition
from ..registry import CALIB, FINAL, GENERATORS, P5_DATA, TRAIN
from .texts import challenge, sentence

GEN = P5_DATA / "gen"
PIPER_VOICES = ["en_US-lessac-medium", "en_US-amy-low", "en_GB-alan-medium", "en_US-ryan-high", "en_GB-jenny_dioco-medium"]


class Writer:
    def __init__(self, generator: str):
        if GENERATORS[generator].split == FINAL:
            raise PermissionError(f"{generator} is a FINAL generator family: not generated before the freeze")
        self.dir = GEN / generator
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta_path = self.dir / "meta.jsonl"
        self.done = {json.loads(l)["file"] for l in self.meta_path.read_text().splitlines()} if self.meta_path.exists() else set()

    def exists(self, name: str) -> bool:
        return name in self.done and (self.dir / name).exists()

    def write(self, name: str, wav: np.ndarray, meta: dict) -> None:
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        peak = float(np.max(np.abs(wav))) or 1.0
        sf.write(p, (wav / peak * 0.9).astype(np.float32), SR)
        with open(self.meta_path, "a") as f:
            f.write(json.dumps({"file": name, **meta}) + "\n")
        self.done.add(name)


def speakers_by_split() -> dict[str, dict[str, list[str]]]:
    part = load_speaker_partition()
    by: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for r in real_clips():
        s = part.get(r["speaker"])
        if s:
            by[s][r["speaker"]].append(r["path"])
    return by


def run_sherpa(n_piper: int = 50, n_voice: int = 15) -> None:
    from .zoo import load_sherpa

    w = Writer("piper")
    for v in PIPER_VOICES:
        g = load_sherpa("piper", v)
        for i in range(n_piper):
            name = f"{v}/{i:03d}.wav"
            if w.exists(name):
                continue
            pool, text = sentence(f"piper:{v}", i)
            o = g.synthesize(text)
            w.write(name, o.wav, {**o.meta, "voice": f"piper:{v}", "speaker": None, "text": text, "pool": pool, "kind": "synthetic"})
        print("piper", v, flush=True)
    for gen in ("kokoro", "kitten"):
        g = load_sherpa(gen)
        w = Writer(gen)
        for sid in range(g.sid_count):
            for i in range(n_voice):
                name = f"sid{sid:02d}/{i:03d}.wav"
                if w.exists(name):
                    continue
                pool, text = sentence(f"{gen}:{sid}", i)
                o = g.synthesize(text, sid=sid)
                w.write(name, o.wav, {**o.meta, "voice": f"{gen}:{sid}", "speaker": None, "text": text, "pool": pool, "kind": "synthetic"})
            print(gen, sid, flush=True)


def run_softvc(n: int = 160) -> None:
    from .zoo import SoftVC

    by = speakers_by_split()[TRAIN]
    files = sorted(f for fs in by.values() for f in fs)
    rng = np.random.default_rng(20260925)
    pick = [files[i] for i in rng.choice(len(files), min(n, len(files)), replace=False)]
    g = SoftVC()
    w = Writer("softvc")
    for i, f in enumerate(pick):
        name = f"{i:03d}.wav"
        if w.exists(name):
            continue
        src = trim_silence(load(f))[: 8 * SR]
        o = g.synthesize(src)
        w.write(name, o.wav, {**o.meta, "voice": "softvc:lj", "speaker": None, "source_file": Path(f).name, "kind": "synthetic"})
    print("softvc", len(pick), flush=True)


def run_knnvc(per_vctk: int = 12, per_libri: int = 2) -> None:
    """Clones of CALIB speakers. Content comes from another CALIB speaker's utterance; the
    matching set is the target's own speech (what an attacker with recordings would have)."""
    from .zoo import KnnVC

    by = speakers_by_split()[CALIB]
    targets = sorted(by)
    g = KnnVC()
    w = Writer("knnvc")
    rng = np.random.default_rng(20260926)
    for t in targets:
        n = per_vctk if t.startswith("vctk56:") else per_libri
        match = g.match_features([trim_silence(load(f)) for f in sorted(by[t])])
        others = [s for s in targets if s != t]
        for i in range(n):
            name = f"{t.replace(':', '_')}/{i:03d}.wav"
            if w.exists(name):
                continue
            src_spk = others[int(rng.integers(0, len(others)))]
            src_file = sorted(by[src_spk])[int(rng.integers(0, len(by[src_spk])))]
            src = trim_silence(load(src_file))[: 8 * SR]
            o = g.synthesize(src, match_feats=match)
            w.write(name, o.wav, {**o.meta, "speaker": t, "voice": t, "content_from": src_spk, "kind": "clone"})
        print("knnvc", t, flush=True)


def coqui_jobs(lines: int = 8, chals: int = 2) -> Path:
    """Jobs for YourTTS and FreeVC clones of VCTK56 TRAIN speakers (run in the TTS environment)."""
    by = speakers_by_split()[TRAIN]
    jobs = []
    for t in sorted(k for k in by if k.startswith("vctk56:")):
        ref_files = sorted(by[t])[:4]
        for gen in ("yourtts", "freevc"):
            for i in range(lines):
                _, text = sentence(f"{gen}:{t}", i)
                jobs.append({"generator": gen, "speaker": t, "reference": ref_files, "text": text, "spoken": text, "kind": "clone",
                             "file": f"{t.replace(':', '_')}/{i:03d}.wav"})
            for i in range(chals):
                phrase, spoken = challenge(f"{gen}:{t}", i)
                jobs.append({"generator": gen, "speaker": t, "reference": ref_files, "text": phrase, "spoken": f"Sure. {spoken}. {spoken}.",
                             "kind": "clone_challenge", "file": f"{t.replace(':', '_')}/ch{i:02d}.wav"})
    p = GEN / "coqui_jobs.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(jobs, indent=1))
    return p


if __name__ == "__main__":
    what = sys.argv[1]
    {"sherpa": run_sherpa, "softvc": run_softvc, "knnvc": run_knnvc}.get(what, lambda: print(coqui_jobs()))()
