"""Run the Coqui clone jobs written by build_dev_corpus.coqui_jobs, inside the TTS environment:

    /home/user/ttsvenv/bin/python backend/kinvox_ml/attacks/run_coqui_jobs.py p5_data/gen/coqui_jobs.json /home/user/tts_models/x

Standalone on purpose (the TTS environment does not have the app's dependencies). Writes to
p5_data/gen/<generator>/ with the same meta.jsonl format as the other generators.
"""

import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

jobs_path, models = Path(sys.argv[1]), Path(sys.argv[2])
jobs = json.loads(jobs_path.read_text())
root = jobs_path.parent


def find(name, fname):
    return glob.glob(str(models / name / "**" / fname), recursive=True)[0]


from TTS.api import TTS  # noqa: E402
from TTS.utils.synthesizer import Synthesizer  # noqa: E402

gens = {j["generator"] for j in jobs}  # load only what the jobs use (the final corpus needs YourTTS only)
yourtts = lj = freevc = None
if "yourtts" in gens:
    yourtts = TTS(model_path=find("tts_models--multilingual--multi-dataset--your_tts", "model_file.pth"),
                  config_path=find("tts_models--multilingual--multi-dataset--your_tts", "config.json"), progress_bar=False)
if "freevc" in gens:
    lj = TTS(model_path=find("tts_models--en--ljspeech--vits", "model_file.pth"), config_path=find("tts_models--en--ljspeech--vits", "config.json"), progress_bar=False)
    freevc = Synthesizer(vc_checkpoint=find("voice_conversion_models--multilingual--vctk--freevc24", "model.pth"),
                         vc_config=find("voice_conversion_models--multilingual--vctk--freevc24", "config.json"), use_cuda=False)


def resample16(x, sr):
    from math import gcd

    from scipy.signal import resample_poly

    g = gcd(int(sr), 16000)
    return resample_poly(np.asarray(x, dtype=np.float32), 16000 // g, int(sr) // g).astype(np.float32)


for j in jobs:
    out_dir = root / j["generator"]
    out = out_dir / j["file"]
    meta_path = out_dir / "meta.jsonl"
    if out.exists():
        continue
    out.parent.mkdir(parents=True, exist_ok=True)
    # reference: concatenate the target's first few utterances (about 10-12 s of speech)
    refs = [sf.read(f, dtype="float32")[0] for f in j["reference"]]
    ref_path = root / "_ref.wav"
    sf.write(ref_path, np.concatenate(refs), 16000)
    t0 = time.perf_counter()
    if j["generator"] == "yourtts":
        wav = yourtts.tts(j["spoken"], speaker_wav=str(ref_path), language="en")
        sr = yourtts.synthesizer.output_sample_rate
    else:
        src = lj.tts(j["spoken"])
        src_path = root / "_src.wav"
        sf.write(src_path, np.asarray(src, dtype=np.float32), lj.synthesizer.output_sample_rate)
        wav = freevc.voice_conversion(source_wav=str(src_path), target_wav=str(ref_path))
        sr = freevc.output_sample_rate
    dt = time.perf_counter() - t0
    y = resample16(wav, sr)
    sf.write(out, y / (np.max(np.abs(y)) or 1) * 0.9, 16000)
    with open(meta_path, "a") as f:
        f.write(json.dumps({"file": j["file"], "generator": j["generator"], "speaker": j["speaker"], "voice": j["speaker"], "text": j["text"],
                            "spoken": j["spoken"], "kind": j["kind"], "gen_seconds": round(dt, 3), "audio_seconds": round(len(y) / 16000, 3),
                            "reference_files": [Path(r).name for r in j["reference"]]}) + "\n")
    print(j["generator"], j["file"], round(dt, 1), flush=True)
for p in (root / "_ref.wav", root / "_src.wav"):
    p.unlink(missing_ok=True)
print("done")
