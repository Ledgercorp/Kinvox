"""Phase 6 FINAL attack generation. Refuses to run before the Phase 6 freeze (freeze6.require_frozen).

    python -m kinvox_ml.p6.gen_final6 toucan|toucan_search|triaan_vc|vqmivc|challenge|knnvc|knnvc_rt|coqui-jobs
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


def _source_speaker(ro: dict, speakers: list[str], tgt: str, rng) -> str:
    """One draw, then walk forward to the next speaker that is not the target AND has reference
    audio to take content from (ears:p090 has none; see _targets)."""
    i = int(rng.integers(len(speakers)))
    for _ in range(len(speakers)):
        s = speakers[i]
        if s != tgt and ro[s]["ref"]:
            return s
        i = (i + 1) % len(speakers)
    raise ValueError("no usable source speaker")


def _targets(plan: dict, gen: str, ro: dict) -> list[str]:
    """Planned targets that can actually be attacked.

    The final partition was committed before the freeze from the speaker list, and one speaker
    (ears:p090) turned out to have too few clips for roles() to give it any reference or trial
    audio. An attacker with no reference audio cannot clone that speaker, so it is skipped and the
    skip is printed; the final report states how many planned targets were unattackable.
    """
    planned = plan["attack_targets"][gen]
    ok = [t for t in planned if ro.get(t, {}).get("ref")]
    skipped = [t for t in planned if t not in set(ok)]
    if skipped:
        print(f"{gen}: {len(skipped)} of {len(planned)} planned targets have no reference audio, skipped: {skipped}", flush=True)
    return ok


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


def challenge() -> None:
    """R2: the issued challenge phrase, synthesised by a fixed-voice TTS (Matcha, TRAIN family) and
    converted into the target's voice by kNN-VC (validated) from the target's `ref` clips."""
    from ..attacks.zoo import KnnVC, load_sherpa

    p, ro = _plan(), _roles()
    targets = _targets(p, "challenge", ro)
    n_per = int(np.ceil(p["attack_plan"]["challenge"] / len(targets)))
    w, vc, tts = FinalWriter("challenge"), KnnVC(), load_sherpa("matcha")
    for tgt in targets:
        mf = None
        for j in range(n_per):
            name = f"{tgt.replace(':', '_')}_{j:02d}.wav"
            if name in w.done:
                continue
            if mf is None:
                mf = vc.match_features([trim_silence(load(r["path"])) for r in ro[tgt]["ref"]])
            phrase, spoken = challenge_text(f"p6:final:chal:{tgt}", j)
            src = tts.synthesize(spoken, sid=0).wav
            w.write(name, vc.synthesize(src, match_feats=mf).wav,
                    {"clip_kind": "challenge-clone", "speaker": tgt, "cloning": True, "text": phrase, "spoken_text": spoken,
                     "content_tts": "matcha", "references": [r["path"] for r in ro[tgt]["ref"]],
                     **_meta("knnvc", [ro[tgt]["ref"][0]["corpus"], "matcha", "kinvox_text"])})


def vqmivc() -> None:
    """Diagnostic only (identity transfer not demonstrated): VQMIVC conversion of other final speakers'
    `ref` speech into each target, references = the target's `ref` clips."""
    from .vqmivc6 import VQMIVC

    p, ro = _plan(), _roles()
    w, vc = FinalWriter("vqmivc"), VQMIVC()
    speakers = sorted(ro)
    rng = np.random.default_rng(6603)
    for tgt in _targets(p, "vqmivc", ro):
        refs = None
        for j in range(p["attack_plan"]["vqmivc"]):
            name = f"{tgt.replace(':', '_')}_{j:02d}.wav"
            src_spk = _source_speaker(ro, speakers, tgt, rng)
            src = ro[src_spk]["ref"][int(rng.integers(len(ro[src_spk]["ref"])))]
            if name in w.done:
                continue
            refs = refs or [trim_silence(load(r["path"])) for r in ro[tgt]["ref"]]
            w.write(name, vc.convert(trim_silence(load(src["path"]))[: 8 * SR], refs),
                    {"clip_kind": "clone-attempt", "speaker": tgt, "cloning": True, "capability": "reference-conversion-not-demonstrated",
                     "content_from": src_spk, "references": [r["path"] for r in ro[tgt]["ref"]],
                     **_meta("vqmivc", [ro[tgt]["ref"][0]["corpus"], src["corpus"]])})


def triaan_vc() -> None:
    """The one validated held-out target-speaker cloner in the FINAL set (capability check: 8/8 closer
    to the target, Resemblyzer gain 0.2362). TriAAN-VC conversion of other final speakers' `ref` speech
    into each target; references = the target's `ref` clips, never enrolment clips."""
    from .triaan6 import TriAAN

    p, ro = _plan(), _roles()
    w, vc = FinalWriter("triaan_vc"), TriAAN()
    speakers = sorted(ro)
    rng = np.random.default_rng(6604)
    for tgt in _targets(p, "triaan_vc", ro):
        refs = None
        for j in range(p["attack_plan"]["triaan_vc"]):
            name = f"{tgt.replace(':', '_')}_{j:02d}.wav"
            src_spk = _source_speaker(ro, speakers, tgt, rng)
            src = ro[src_spk]["ref"][int(rng.integers(len(ro[src_spk]["ref"])))]
            if name in w.done:
                continue
            refs = refs or [trim_silence(load(r["path"])) for r in ro[tgt]["ref"]]
            w.write(name, vc.convert(trim_silence(load(src["path"]))[: 8 * SR], refs),
                    {"clip_kind": "clone", "speaker": tgt, "cloning": True, "capability": "reference-conversion-validated",
                     "content_from": src_spk, "references": [r["path"] for r in ro[tgt]["ref"]],
                     **_meta("triaan_vc", [ro[tgt]["ref"][0]["corpus"], src["corpus"]])})


def toucan_search(generator: str = "toucan_search", texts=None) -> None:
    from resemblyzer import VoiceEncoder, preprocess_wav

    from .toucan6 import Toucan

    p, ro = _plan(), _roles()
    t, enc = Toucan(), VoiceEncoder("cpu")
    E = _search_table(t, enc)
    w = FinalWriter(generator)
    targets = _targets(p, "toucan_search", ro)
    n_per = p["attack_plan"]["toucan_search"]
    for tgt in targets:
        refs = ro[tgt]["ref"]
        e_ref = enc.embed_speaker([preprocess_wav(trim_silence(load(r["path"])), source_sr=SR) for r in refs])
        sims = E @ e_ref
        seed = int(np.argmax(sims))
        for j in range(n_per):
            name = f"{tgt.replace(':', '_')}_{j:02d}.wav"
            if name in w.done:
                continue
            text = _lines(f"p6:final:ts:{tgt}", n_per)[j]
            y = _to16(t.synthesize(text, seed), t.sr)
            w.write(name, y, {"clip_kind": "lookalike", "speaker": tgt, "cloning": False, "capability": "voice-search-lookalike",
                              "voice": f"toucan:{seed}", "oracle": "resemblyzer", "oracle_similarity": round(float(sims[seed]), 4),
                              "text": text, "references": [r["path"] for r in refs],
                              **_meta("toucan_search", [refs[0]["corpus"], "kinvox_text"])})


def knnvc(chunked: bool = False) -> None:
    from ..attacks.zoo import KnnVC
    from .rt_harness import knnvc_chunked

    p, ro = _plan(), _roles()
    gen = "knnvc_rt" if chunked else "knnvc"
    targets = _targets(p, gen, ro)
    n_total = p["attack_plan"][gen] if chunked else p["attack_plan"]["knnvc"] * len(targets)
    w, vc = FinalWriter(gen), KnnVC()
    rng = np.random.default_rng(6601 if chunked else 6600)
    speakers = sorted(ro)
    cache = {}
    for i in range(n_total):
        tgt = targets[i % len(targets)] if chunked else targets[i // p["attack_plan"]["knnvc"]]
        src_spk = _source_speaker(ro, speakers, tgt, rng)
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
    for i, tgt in enumerate(t for t in _targets(p, "freevc", ro) for _ in range(p["attack_plan"]["freevc"])):
        src_spk = _source_speaker(ro, speakers, tgt, rng)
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
        challenge()
    elif cmd == "vqmivc":
        vqmivc()
    elif cmd == "triaan_vc":
        triaan_vc()
    elif cmd == "knnvc":
        knnvc()
    elif cmd == "knnvc_rt":
        knnvc(chunked=True)
    elif cmd == "coqui-jobs":
        print(coqui_jobs())
