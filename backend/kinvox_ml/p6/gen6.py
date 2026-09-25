"""Phase 6 development attack/automation generation (never FINAL generators: refused).

    python -m kinvox_ml.p6.gen6 coqui-jobs      # -> p6_data/gen/coqui_jobs.json (run with run_coqui6.py in the TTS venv)
    python -m kinvox_ml.p6.gen6 knnvc           # CALIB cloning family, CALIB targets only
    python -m kinvox_ml.p6.gen6 sherpa          # kokoro / matcha automation voices (TRAIN families)

Per-speaker utterance roles (deterministic, shared with evaluation): the first 3 by hash enrol,
the next 3 are the attacker's reference audio, the rest are genuine trials. An attack never uses
the enrolment audio. Clone content comes from real utterances of OTHER speakers, often from
another corpus, so every corpus has both classes with its own recording characteristics.
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from ..attacks.texts import challenge, sentence
from ..audio import SR, load, trim_silence
from . import provenance
from .genuine import OUT
from .registry6 import FINAL, GENERATORS6
from .texts6 import ACCESSIBILITY, FOREIGN, IVR, VOICEMAIL, pick

GEN = OUT / "gen"
DEV_CORPORA = ("vctk56", "librispeech", "speech_commands", "audiomnist")
N_ENROL, N_REF = 3, 3


def _h(*a) -> str:
    return hashlib.sha256(":".join(map(str, a)).encode()).hexdigest()


def genuine(split: str | None = None) -> list[dict]:
    recs = [json.loads(l) for l in (OUT / "genuine.jsonl").read_text().splitlines() if l.strip()]
    return [r for r in recs if r["label"] == "bonafide" and (split is None or r["split"] == split)]


def roles(recs: list[dict]) -> dict[str, dict[str, list[dict]]]:
    by = collections.defaultdict(list)
    for r in recs:
        by[r["speaker"]].append(r)
    out = {}
    for spk, rs in by.items():
        rs = sorted(rs, key=lambda r: _h("kinvox-p6-roles", r["clip_id"]))
        out[spk] = {"enrol": rs[:N_ENROL], "ref": rs[N_ENROL:N_ENROL + N_REF], "trial": rs[N_ENROL + N_REF:]}
    return out


def _guard(generator: str) -> None:
    if GENERATORS6[generator].split == FINAL:
        raise PermissionError(f"{generator} is a Phase 6 FINAL family: generated only after the freeze")


def _meta(generator: str, inputs: list[str]) -> dict:
    g = GENERATORS6[generator]
    return {"generator": generator, "architecture_family": g.architecture_family, "vocoder_family": g.vocoder_family,
            "provenance": provenance.derivative([g.provenance, *inputs])}


def coqui_jobs(n_tts: int = 80, n_foreign: int = 30, n_freevc: int = 250) -> Path:
    jobs = []
    for gen, model in (("tacotron2", "tts_models/en/ljspeech/tacotron2-DDC"), ("glowtts", "tts_models/en/ljspeech/glow-tts"),
                       ("speedyspeech", "tts_models/en/ljspeech/speedy-speech"), ("fastpitch", "tts_models/en/ljspeech/fast_pitch")):
        _guard(gen)
        for i in range(n_tts):
            if i % 4 == 3:
                text, kind = pick(IVR + VOICEMAIL + ACCESSIBILITY, f"p6:{gen}", i), "automation"
            else:
                text, kind = sentence(f"p6:{gen}", i)[1], "tts"
            jobs.append({"kind": "tts", "generator": gen, "model": model, "text": text, "file": f"{i:03d}.wav", "clip_kind": kind,
                         "speaker": None, **_meta(gen, ["kinvox_text"])})
    for lang, texts in FOREIGN.items():
        for i in range(n_foreign):
            jobs.append({"kind": "tts", "generator": "cv_vits", "model": f"tts_models/{lang}/cv/vits", "text": pick(texts, f"p6:{lang}", i),
                         "file": f"{lang}/{i:03d}.wav", "clip_kind": "tts-foreign", "language": lang, "speaker": None, **_meta("cv_vits", ["kinvox_text"])})
    # FreeVC (TRAIN cloning family) on TRAIN speakers of every development corpus; content from other TRAIN speakers
    tr = [r for r in genuine("train") if r["corpus"] in DEV_CORPORA]
    ro = roles(tr)
    spks = sorted(ro, key=lambda s: _h("kinvox-p6-freevc", s))
    rng = np.random.default_rng(6001)
    for i in range(n_freevc):
        tgt = spks[i % len(spks)]
        if len(ro[tgt]["ref"]) < 2:
            continue
        src_spk = spks[int(rng.integers(len(spks)))]
        if src_spk == tgt or not ro[src_spk]["trial"]:
            continue
        src = ro[src_spk]["trial"][int(rng.integers(len(ro[src_spk]["trial"])))]
        corpus = ro[tgt]["ref"][0]["corpus"]
        jobs.append({"kind": "freevc", "generator": "freevc", "source": src["path"], "references": [r["path"] for r in ro[tgt]["ref"]],
                     "file": f"{tgt.replace(':', '_')}/{i:03d}.wav", "clip_kind": "clone", "speaker": tgt, "target_corpus": corpus,
                     "content_from": src["speaker"], "content_corpus": src["corpus"],
                     **_meta("freevc", [ro[tgt]["ref"][0]["corpus"], src["corpus"]])})
    p = GEN / "coqui_jobs.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(jobs, indent=1))
    print(len(jobs), "jobs ->", p)
    return p


class Writer:
    def __init__(self, generator: str):
        _guard(generator)
        self.dir = GEN / generator
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = self.dir / "meta.jsonl"
        self.done = {json.loads(l)["file"] for l in self.meta.read_text().splitlines()} if self.meta.exists() else set()

    def write(self, name, wav, meta):
        p = self.dir / name
        p.parent.mkdir(parents=True, exist_ok=True)
        wav = np.asarray(wav, np.float32)
        sf.write(p, wav / (float(np.max(np.abs(wav))) or 1.0) * 0.9, SR, subtype="PCM_16")
        with open(self.meta, "a") as f:
            f.write(json.dumps({"file": name, **meta}) + "\n")
        self.done.add(name)


def knnvc(n: int = 250) -> None:
    from ..attacks.zoo import KnnVC

    cal = [r for r in genuine("calib") if r["corpus"] in DEV_CORPORA]
    ro = roles(cal)
    spks = sorted([s for s in ro if len(ro[s]["ref"]) >= 2], key=lambda s: _h("kinvox-p6-knnvc", s))
    g, w = KnnVC(), Writer("knnvc")
    rng = np.random.default_rng(6002)
    cache = {}
    for i in range(n):
        tgt = spks[i % len(spks)]
        name = f"{tgt.replace(':', '_')}/{i:03d}.wav"
        if name in w.done:
            continue
        src_spk = spks[int(rng.integers(len(spks)))]
        if src_spk == tgt or not ro[src_spk]["trial"]:
            continue
        src = ro[src_spk]["trial"][int(rng.integers(len(ro[src_spk]["trial"])))]
        if tgt not in cache:
            cache.clear()
            cache[tgt] = g.match_features([trim_silence(load(r["path"])) for r in ro[tgt]["ref"]])
        o = g.synthesize(trim_silence(load(src["path"])), match_feats=cache[tgt])
        w.write(name, o.wav, {**o.meta, "clip_kind": "clone", "speaker": tgt, "target_corpus": ro[tgt]["ref"][0]["corpus"],
                              "content_from": src["speaker"], "content_corpus": src["corpus"], "references": [r["path"] for r in ro[tgt]["ref"]],
                              **_meta("knnvc", [ro[tgt]["ref"][0]["corpus"], src["corpus"]])})
        if i % 25 == 0:
            print("knnvc", i, flush=True)


def sherpa(n: int = 60) -> None:
    """Automation voices from TRAIN families (benign IVR / voicemail / accessibility speech)."""
    from ..attacks.zoo import load_sherpa

    for gen, sids in (("kokoro", list(range(11))), ("matcha", [0])):
        g, w = load_sherpa(gen), Writer(gen)
        for i in range(n):
            name = f"auto_{i:03d}.wav"
            if name in w.done:
                continue
            text = pick(IVR + VOICEMAIL + ACCESSIBILITY, f"p6:{gen}:auto", i)
            sid = sids[i % len(sids)]
            o = g.synthesize(text, sid=sid)
            w.write(name, o.wav, {**o.meta, "clip_kind": "automation", "speaker": None, "voice": f"{gen}:{sid}", "text": text,
                                  **_meta(gen, ["kinvox_text"])})
        print(gen, "done", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"coqui-jobs": coqui_jobs, "knnvc": knnvc, "sherpa": sherpa}[cmd]()
