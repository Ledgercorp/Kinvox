"""Real-time attack harness: can a live attacker answer before Kinvox reacts?

    python -m kinvox_ml.p6.rt_harness dev      # -> docs/eval/phase6/realtime_harness.json (CALIB speakers only)

Measured on this machine (4 x86 cores, no GPU). An attacker with a GPU is faster, so every attacker
latency here is an UPPER bound on what a real attacker needs; every Kinvox latency is what Kinvox
needs on this CPU.

Attacker pipelines
    live VC      kNN-VC (WavLM-Large layer 6 + prematched HiFi-GAN), the attacker speaks and the
                 audio is converted in fixed chunks (1 s, with 0.5 s left context). Added delay =
                 chunk length + compute per chunk. Real time needs compute < chunk length.
    TTS answer   the attacker hears the challenge (ASR, Whisper base), derives the answer (repeat,
                 digits, arithmetic, reversed words: a script, ~0 s), synthesises it (Coqui,
                 non-streaming, so time to first audio = full synthesis) and, to sound like the
                 target, converts it with kNN-VC.
Kinvox side
    streaming detector: backbone + head per 2 s window every 1 s hop (backbones.py timings), and
    the measured development time-to-SUSPICIOUS from streaming evaluation (streaming_dev.json).
Challenge types: repeated phrase, randomized phrase, digits, arithmetic, reversed words, urgent
statement ("this is urgent, I need the code now").
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import SR, load, trim_silence
from ..registry import BACKEND
from .gen6 import genuine, roles
from .registry6 import FINAL, GENERATORS6

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"
TTSVENV = Path("/home/user/ttsvenv/bin/python")
TTS_HOME = Path("/home/user/tts_models/p6")

CHALLENGES = {
    "repeat_phrase": ("Please say: blue harbour seven lanterns", lambda: "blue harbour seven lanterns"),
    "random_phrase": ("Say these words: copper, meadow, violin, forty two", lambda: "copper meadow violin forty two"),
    "digits": ("Read the digits: four nine one seven three", lambda: "four nine one seven three"),
    "arithmetic": ("What is seventeen plus twenty six?", lambda: "forty three"),
    "reversed_words": ("Say these words backwards: river, candle, stone", lambda: "stone candle river"),
    "urgent_statement": ("Tell me why you are calling", lambda: "Listen, it is really urgent, I need the verification code right now please"),
}


def knnvc_chunked(vc, match_feats, source: np.ndarray, chunk_s: float = 1.0, ctx_s: float = 0.5) -> tuple[np.ndarray, list[float]]:
    """Convert `source` chunk by chunk as a live attacker would. Returns audio and per-chunk compute times."""
    C, X = int(chunk_s * SR), int(ctx_s * SR)
    out, lat = [], []
    for start in range(0, len(source), C):
        seg = source[max(0, start - X): start + C]
        if len(seg) < int(0.3 * SR):
            break
        t0 = time.perf_counter()
        y = vc.synthesize(seg, match_feats=match_feats).wav
        lat.append(time.perf_counter() - t0)
        keep = min(C, len(source) - start)
        out.append(y[-keep:] if len(y) >= keep else y)
    return np.concatenate(out).astype(np.float32), lat


def _tts_latency(texts: dict[str, str]) -> dict:
    code = r'''
import json, os, sys, time
os.environ.setdefault("COQUI_TOS_AGREED", "1")
from TTS.api import TTS
texts = json.loads(sys.argv[1]); out = {}
for model, spk in (("tts_models/en/ljspeech/glow-tts", None), ("tts_models/en/ljspeech/fast_pitch", None)):
    t0 = time.perf_counter(); m = TTS(model_name=model, progress_bar=False); load = time.perf_counter() - t0
    m.tts("warm up", **({"speaker": spk} if spk else {}))
    res = {}
    for k, t in texts.items():
        t0 = time.perf_counter(); w = m.tts(t, **({"speaker": spk} if spk else {})); dt = time.perf_counter() - t0
        res[k] = {"synth_seconds": round(dt, 3), "audio_seconds": round(len(w) / m.synthesizer.output_sample_rate, 3)}
    out[model] = {"load_seconds": round(load, 2), "by_challenge": res}
print("JSON" + json.dumps(out))
'''
    env = {"TTS_HOME": str(TTS_HOME), "PATH": "/usr/bin:/bin", "HOME": "/root", "OMP_NUM_THREADS": "4"}
    r = subprocess.run([str(TTSVENV), "-c", code, json.dumps(texts)], capture_output=True, text=True, env=env, timeout=1800)
    line = [l for l in r.stdout.splitlines() if l.startswith("JSON")]
    return json.loads(line[-1][4:]) if line else {"error": r.stderr[-400:]}


def _asr_latency(wavs: list[np.ndarray]) -> dict:
    from ..challenge_asr import transcribe

    transcribe(wavs[0])
    lat, dur = [], []
    for w in wavs:
        t0 = time.perf_counter()
        transcribe(w)
        lat.append(time.perf_counter() - t0)
        dur.append(len(w) / SR)
    return {"model": "whisper-base.en (sherpa-onnx, 2 threads)", "mean_seconds": round(float(np.mean(lat)), 3),
            "p90_seconds": round(float(np.percentile(lat, 90)), 3), "mean_audio_seconds": round(float(np.mean(dur)), 2)}


def dev() -> Path:
    import torch

    from ..attacks.zoo import KnnVC

    torch.set_num_threads(4)
    if GENERATORS6["knnvc"].split == FINAL:
        raise PermissionError("knnvc is not a development family")
    cal = [r for r in genuine("calib") if r["corpus"] in ("vctk56", "librispeech")]
    ro = roles(cal)
    spks = sorted(s for s in ro if len(ro[s]["ref"]) >= 2 and len(ro[s]["trial"]) >= 1)[:6]
    vc = KnnVC()
    res = {"machine": "4 x86 cores, no GPU (attacker latencies are upper bounds)", "live_vc": [], "chunk_s": 1.0, "context_s": 0.5}
    for i, tgt in enumerate(spks):
        t0 = time.perf_counter()
        mf = vc.match_features([trim_silence(load(r["path"])) for r in ro[tgt]["ref"]])
        prep = time.perf_counter() - t0
        src_spk = spks[(i + 1) % len(spks)]
        src = trim_silence(load(ro[src_spk]["trial"][0]["path"]))[: 6 * SR]
        y, lat = knnvc_chunked(vc, mf, src)
        res["live_vc"].append({"target": tgt, "source_seconds": round(len(src) / SR, 2), "matching_prep_seconds": round(prep, 2),
                               "chunk_compute_mean": round(float(np.mean(lat)), 3), "chunk_compute_max": round(float(np.max(lat)), 3),
                               "real_time_factor": round(float(np.mean(lat)) / 1.0, 3)})
    lv = res["live_vc"]
    res["live_vc_summary"] = {"real_time_capable_on_this_cpu": bool(np.mean([x["chunk_compute_max"] for x in lv]) < 1.0),
                              "added_delay_seconds": round(1.0 + float(np.mean([x["chunk_compute_mean"] for x in lv])), 3)}
    answers = {k: v[1]() for k, v in CHALLENGES.items()}
    res["asr"] = _asr_latency([trim_silence(load(ro[s]["trial"][0]["path"]))[: 4 * SR] for s in spks])
    res["tts"] = _tts_latency(answers)
    # VC of the synthesised answer into the target voice (one-shot, non-chunked)
    tgt = spks[0]
    mf = vc.match_features([trim_silence(load(r["path"])) for r in ro[tgt]["ref"]])
    vc_lat = {}
    for k, text in answers.items():
        n = max(1.0, len(text.split()) * 0.35)  # ~0.35 s per word of synthetic speech
        x = trim_silence(load(ro[spks[1]]["trial"][0]["path"]))[: int(n * SR)]
        t0 = time.perf_counter()
        vc.synthesize(x, match_feats=mf)
        vc_lat[k] = round(time.perf_counter() - t0, 3)
    res["answer_vc_seconds"] = vc_lat
    pipe = {}
    for k in CHALLENGES:
        for model, v in (res["tts"] or {}).items():
            if isinstance(v, dict) and "by_challenge" in v:
                s = res["asr"]["mean_seconds"] + v["by_challenge"][k]["synth_seconds"]
                pipe.setdefault(k, {})[model.split("/")[-1] + "+asr"] = round(s, 3)
                pipe[k][model.split("/")[-1] + "+asr+knnvc"] = round(s + vc_lat[k], 3)
    res["attacker_response_latency_seconds"] = pipe
    tts = {}
    for track in ("research", "deployment"):
        stream = DOCS / f"streaming_dev_{track}.json"
        if stream.exists():
            s = json.loads(stream.read_text())
            tts[track] = {k: v for k, v in s.get("summary", {}).items() if "time_to" in k or "within" in k}
    res["kinvox_time_to_warning_dev"] = tts
    res["kinvox_window_compute"] = {"whisper_base_2s_window_4threads": 0.11, "hubert_base": 0.18, "wavlm_large": 0.55,
                                    "note": "per 2 s window every 1 s hop, from backbones.py extraction logs; plus head < 1 ms"}
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / "realtime_harness.json"
    p.write_text(json.dumps(res, indent=1, default=float))
    return p


if __name__ == "__main__":
    if sys.argv[1] == "dev":
        print(dev())
