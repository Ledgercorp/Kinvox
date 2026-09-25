"""Standalone Coqui runner for Phase 6 development generation (runs in the TTS virtualenv).

    TTS_HOME=/home/user/tts_models/p6 /path/to/ttsvenv/bin/python kinvox_ml/p6/run_coqui6.py <jobs.json> <out_root>

Job kinds
    {"kind": "tts", "generator", "model", "text", "speaker"?, "file", ...meta}
    {"kind": "freevc", "generator": "freevc", "source", "references": [...], "file", ...meta}
Outputs are 16 kHz mono, peak-normalised to 0.9. Resumable (existing files are skipped).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

jobs_path, root = Path(sys.argv[1]), Path(sys.argv[2])
jobs = json.loads(jobs_path.read_text())
os.environ.setdefault("COQUI_TOS_AGREED", "1")

if "final_gen" in str(root):  # Phase 6 FINAL: refuse before the freeze (freeze6 is stdlib-only)
    import importlib.util

    _spec = importlib.util.spec_from_file_location("freeze6", Path(__file__).with_name("freeze6.py"))
    _f6 = importlib.util.module_from_spec(_spec)
    _spec.loader.exec_module(_f6)
    _f6.require_frozen()

from TTS.api import TTS  # noqa: E402

_models: dict[str, object] = {}


def model(name: str, vocoder: str | None = None):
    key = f"{name}|{vocoder}"
    if key not in _models:
        _models.clear()  # one model in memory at a time
        if vocoder:  # local model directory + a non-default vocoder (FINAL: WaveGrad)
            ck = next(p for p in Path(name).glob("*.pth") if "model" in p.name)
            _models[key] = TTS(model_path=str(ck), config_path=str(Path(name) / "config.json"),
                               vocoder_path=str(Path(vocoder) / "model.pth"), vocoder_config_path=str(Path(vocoder) / "config.json"),
                               progress_bar=False)
        else:
            _models[key] = TTS(model_name=name, progress_bar=False)
    return _models[key]


def to16(x, sr):
    from math import gcd

    x = np.asarray(x, dtype=np.float32)
    g = gcd(int(sr), 16000)
    return resample_poly(x, 16000 // g, int(sr) // g).astype(np.float32) if sr != 16000 else x


jobs.sort(key=lambda j: (j.get("model", j["kind"]), j["file"]))
for j in jobs:
    out = root / j["generator"] / j["file"]
    if out.exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    try:
        if j["kind"] == "tts":
            m = model(j["model"], j.get("vocoder"))
            kw = {}
            if j.get("speaker") is not None:
                kw["speaker"] = j["speaker"]
            wav = m.tts(j["text"], **kw)
            sr = m.synthesizer.output_sample_rate
        else:
            m = model("voice_conversion_models/multilingual/vctk/freevc24")
            ref = out.with_suffix(".ref.wav")
            sf.write(ref, np.concatenate([sf.read(f, dtype="float32")[0] for f in j["references"]]), 16000)
            wav = m.voice_conversion(source_wav=j["source"], target_wav=str(ref))
            ref.unlink(missing_ok=True)
            sr = m.voice_converter.output_sample_rate
    except Exception as exc:
        print("FAILED", j["file"], repr(exc)[:200], flush=True)
        continue
    dt = time.perf_counter() - t0
    y = to16(wav, sr)
    y = y / (np.max(np.abs(y)) or 1.0) * 0.9
    sf.write(out, y, 16000, subtype="PCM_16")
    meta = {k: v for k, v in j.items() if k not in ("kind",)}
    meta.update({"gen_seconds": round(dt, 3), "audio_seconds": round(len(y) / 16000, 3), "native_sr": int(sr)})
    with open(root / j["generator"] / "meta.jsonl", "a") as f:
        f.write(json.dumps(meta) + "\n")
    print(j["generator"], j["file"], round(dt, 1), flush=True)
print("done", flush=True)
