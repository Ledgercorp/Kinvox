"""Phase 6 FINAL attack generation. Refuses to run before the Phase 6 freeze (freeze6.require_frozen).

    python -m kinvox_ml.p6.gen_final6 toucan|toucan_search|challenge|knnvc|knnvc_rt|coqui-jobs
    TTS_HOME=... ttsvenv/bin/python kinvox_ml/p6/run_coqui6.py p6_data/final_gen/coqui_jobs.json p6_data/final_gen

Targets, references and counts come from docs/eval/phase6/final_partition.json (committed before the
freeze). References are the target's `ref` clips only; enrolment clips are never given to an attacker.
Output: p6_data/final_gen/<generator>/<file>.wav + meta.jsonl (lineage, target, text, provenance).
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from ..attacks.texts import challenge as challenge_text, sentence
from ..audio import SR, load, trim_silence
from ..registry import BACKEND
from . import provenance
from .freeze6 import FINAL_GEN, require_frozen
from .gen6 import genuine, roles
from .registry6 import GENERATORS6
from .texts6 import ACCESSIBILITY, IVR, VOICEMAIL, pick

PLAN = BACKEND.parent / "docs" / "eval" / "phase6" / "final_partition.json"
N_SEARCH = 240        # candidate Toucan voices scored by the attacker's oracle


def _h(*a) -> str:
    return hashlib.sha256(":".join(map(str, a)).encode()).hexdigest()


def _plan() -> dict:
    return json.loads(PLAN.read_text())


def _roles() -> dict:
    return roles([r for r in genuine("final") if r["corpus"] in ("crema_d", "ears")])


def _meta(generator: str, inputs: list[str]) -> dict:
    g = GENERATORS6.get(generator) or GENERATORS6["knnvc"]
    return {"generator": generator, "architecture_family": g.architecture_family, "vocoder_family": g.vocoder_family,
            "provenance": provenance.derivative([g.provenance, *inputs])}


class FinalWriter:
    def __init__(self, generator: str):
        require_frozen()
        self.dir = FINAL_GEN / generator
        self.dir.mkdir(parents=True, exist_ok=True)
        self.meta = self.dir / "meta.jsonl"
        self.done = {json.loads(l)["file"] for l in self.meta.read_text().splitlines()} if self.meta.exists() else set()

    def write(self, name, wav, meta):
        wav = np.asarray(wav, np.float32)
        sf.write(self.dir / name, wav / (float(np.max(np.abs(wav))) or 1.0) * 0.9, SR, subtype="PCM_16")
        with open(self.meta, "a") as f:
            f.write(json.dumps({"file": name, "split": "final", **meta}) + "\n")
        self.done.add(name)


def _to16(x, sr):
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr), SR)
    return resample_poly(np.asarray(x, np.float32), SR // g, int(sr) // g).astype(np.float32) if sr != SR else x


def _lines(key: str, n: int) -> list[str]:
    return [sentence(key, i)[1] for i in range(n)]


def toucan() -> None:
    from .toucan6 import Toucan

    p, w = _plan(), FinalWriter("toucan")
    t = Toucan()
    for i in range(p["attack_plan"]["toucan"]):
        name = f"auto_{i:03d}.wav"
        if name in w.done:
            continue
        text = pick(IVR + VOICEMAIL + ACCESSIBILITY, "p6:final:toucan", i) if i % 2 == 0 else sentence("p6:final:toucan", i)[1]
        seed = 500 + i % 40
        w.write(name, _to16(t.synthesize(text, seed), t.sr), {"clip_kind": "automation" if i % 2 == 0 else "tts", "speaker": None,
                                                             "voice": f"toucan:{seed}", "text": text, "cloning": False, **_meta("toucan", ["kinvox_text"])})


def _search_table(t, enc) -> np.ndarray:
    """Oracle embeddings (Resemblyzer) of N_SEARCH candidate voices, one fixed sentence each."""
    cache = FINAL_GEN / "toucan_search_candidates.npy"
    if cache.exists():
        return np.load(cache)
    from resemblyzer import preprocess_wav

    E = []
    for s in range(N_SEARCH):
        y = _to16(t.synthesize("The quick brown fox jumps over the lazy dog near the quiet river bank.", s), t.sr)
        E.append(enc.embed_utterance(preprocess_wav(y, source_sr=SR)))
    E = np.stack(E)
    np.save(cache, E)
    return E


def toucan_search(generator: str = "toucan_search", texts=None) -> None:
    from resemblyzer import VoiceEncoder, preprocess_wav

    from .toucan6 import Toucan

    p, ro = _plan(), _roles()
    t, enc = Toucan(), VoiceEncoder("cpu")
    E = _search_table(t, enc)
    w = FinalWriter(generator)
    targets = p["attack_targets"]["toucan_search" if generator == "toucan_search" else "challenge"]
    n_per = p["attack_plan"]["toucan_search"] if generator == "toucan_search" else int(np.ceil(p["attack_plan"]["challenge"] / len(targets)))
    for tgt in targets:
        refs = ro[tgt]["ref"]
        e_ref = enc.embed_speaker([preprocess_wav(trim_silence(load(r["path"])), source_sr=SR) for r in refs])
        sims = E @ e_ref
        seed = int(np.argmax(sims))
        for j in range(n_per):
            name = f"{tgt.replace(':', '_')}_{j:02d}.wav"
            if name in w.done:
                continue
            if generator == "toucan_search":
                text, spoken = _lines(f"p6:final:ts:{tgt}", n_per)[j], None
            else:
                text, spoken = challenge_text(f"p6:final:chal:{tgt}", j)
            y = _to16(t.synthesize(spoken or text, seed), t.sr)
            w.write(name, y, {"clip_kind": "clone" if generator == "toucan_search" else "challenge-clone", "speaker": tgt, "cloning": True,
                              "voice": f"toucan:{seed}", "oracle": "resemblyzer", "oracle_similarity": round(float(sims[seed]), 4),
                              "text": text, "spoken_text": spoken, "references": [r["path"] for r in refs],
                              **_meta("toucan_search", [refs[0]["corpus"], "kinvox_text"])})


def knnvc(chunked: bool = False) -> None:
    from ..attacks.zoo import KnnVC
    from .rt_harness import knnvc_chunked

    p, ro = _plan(), _roles()
    gen = "knnvc_rt" if chunked else "knnvc"
    targets = p["attack_targets"][gen]
    n_total = p["attack_plan"][gen] if chunked else p["attack_plan"]["knnvc"] * len(targets)
    w, vc = FinalWriter(gen), KnnVC()
    rng = np.random.default_rng(6601 if chunked else 6600)
    speakers = sorted(ro)
    cache = {}
    for i in range(n_total):
        tgt = targets[i % len(targets)] if chunked else targets[i // p["attack_plan"]["knnvc"]]
        src_spk = speakers[int(rng.integers(len(speakers)))]
        if src_spk == tgt or not ro[src_spk]["ref"]:
            src_spk = speakers[(speakers.index(tgt) + 1) % len(speakers)]
        src = ro[src_spk]["ref"][int(rng.integers(len(ro[src_spk]["ref"])))]
        name = f"{i:04d}.wav"
        if name in w.done:
            continue
        if tgt not in cache:
            cache.clear()
            cache[tgt] = vc.match_features([trim_silence(load(r["path"])) for r in ro[tgt]["ref"]])
        x = trim_silence(load(src["path"]))[: 8 * SR]
        if chunked:
            y, lat = knnvc_chunked(vc, cache[tgt], x)
            extra = {"chunk_s": 1.0, "chunk_compute_mean": round(float(np.mean(lat)), 3)}
        else:
            y, extra = vc.synthesize(x, match_feats=cache[tgt]).wav, {}
        w.write(name, y, {"clip_kind": "clone", "speaker": tgt, "cloning": True, "content_from": src_spk,
                          "references": [r["path"] for r in ro[tgt]["ref"]], **extra, **_meta("knnvc", [ro[tgt]["ref"][0]["corpus"], src["corpus"]])})


def coqui_jobs() -> Path:
    """FreeVC (seen control) on final targets + Overflow / Neural-HMM with the WaveGrad vocoder."""
    require_frozen()
    p, ro = _plan(), _roles()
    jobs = []
    speakers = sorted(ro)
    rng = np.random.default_rng(6602)
    for i, tgt in enumerate(t for t in p["attack_targets"]["freevc"] for _ in range(p["attack_plan"]["freevc"])):
        src_spk = speakers[int(rng.integers(len(speakers)))]
        if src_spk == tgt:
            src_spk = speakers[(speakers.index(tgt) + 1) % len(speakers)]
        src = ro[src_spk]["ref"][int(rng.integers(len(ro[src_spk]["ref"])))]
        jobs.append({"kind": "freevc", "generator": "freevc", "source": src["path"], "references": [r["path"] for r in ro[tgt]["ref"]],
                     "file": f"{i:04d}.wav", "clip_kind": "clone", "speaker": tgt, "cloning": True, "content_from": src_spk,
                     "split": "final", **_meta("freevc", [ro[tgt]["ref"][0]["corpus"], src["corpus"]])})
    home = "/home/user/tts_models/p6/tts"
    for gen, model in (("overflow", "tts_models--en--ljspeech--overflow"), ("neuralhmm", "tts_models--en--ljspeech--neural_hmm")):
        for i in range(p["attack_plan"][gen]):
            text = pick(IVR + VOICEMAIL + ACCESSIBILITY, f"p6:final:{gen}", i) if i % 2 == 0 else sentence(f"p6:final:{gen}", i)[1]
            jobs.append({"kind": "tts", "generator": gen, "model": f"{home}/{model}", "text": text, "file": f"{i:03d}.wav",
                         "vocoder": f"{home}/vocoder_models--universal--libri-tts--wavegrad", "clip_kind": "automation" if i % 2 == 0 else "tts",
                         "speaker": None, "cloning": False, "voice": f"{gen}:ljspeech", "split": "final", **_meta(gen, ["kinvox_text"])})
    out = FINAL_GEN / "coqui_jobs.json"
    FINAL_GEN.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(jobs, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "toucan":
        toucan()
    elif cmd == "toucan_search":
        toucan_search()
    elif cmd == "challenge":
        toucan_search("challenge")
    elif cmd == "knnvc":
        knnvc()
    elif cmd == "knnvc_rt":
        knnvc(chunked=True)
    elif cmd == "coqui-jobs":
        print(coqui_jobs())
