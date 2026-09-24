"""Add YourTTS (CALIBRATION generator, "seen") and FreeVC (DEVELOPMENT generator, unseen by
calibration) clones to the Phase 4 final tree, so R4 (seen generator, unseen speakers) and R5
(two unseen families: FreeVC + Tortoise) can both be measured on the same targets.

    /home/user/ttsvenv/bin/python -m scripts.build_phase4_coqui eval_data_p4 --models /home/user/tts_models/x --lines 7 --challenges 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.build_clone_corpus import SCAM_LINES, load_generators, sha, write  # noqa: E402
from scripts.build_phase4_final import challenge_phrase  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--lines", type=int, default=7)
    ap.add_argument("--challenges", type=int, default=2)
    ap.add_argument("--seed", type=int, default=20260925)
    args = ap.parse_args()
    manifest_path = args.data / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text())

    def save() -> None:  # merge: the Tortoise builder may be writing the same file
        cur = json.loads(manifest_path.read_text())
        for k in ("files", "generators"):
            cur.setdefault(k, {}).update(manifest.get(k, {}))
        manifest_path.write_text(json.dumps(cur, indent=1))
    manifest["generators"]["yourtts"] = {**manifest["generators"].get("yourtts", {}), "source": "github.com/coqui-ai/TTS release v0.10.1_models",
                                         "license": "CC BY-NC-ND 4.0", "family": "VITS zero-shot TTS", "role": "CALIBRATION generator (seen)"}
    manifest["generators"]["freevc"] = {**manifest["generators"].get("freevc", {}), "source": "github.com/coqui-ai/TTS release v0.13.0_models",
                                        "license": "MIT", "family": "WavLM-bottleneck voice conversion",
                                        "role": "DEVELOPMENT generator: never in calibration; its Phase 3 final results were seen (unseen-by-calibration, seen-by-developer)"}
    gens = load_generators(args.models)
    rng = np.random.default_rng(args.seed)
    targets = sorted(p for p in (args.data / "speakers").iterdir() if (p / "enroll").exists())
    t0 = time.time()
    for i, d in enumerate(targets):
        ref = str(sorted((d / "enroll").glob("*"))[0])
        lines = [SCAM_LINES[(i + k) % len(SCAM_LINES)] for k in range(args.lines)]
        chals = [challenge_phrase(rng) for _ in range(args.challenges)]
        for g in ("yourtts", "freevc"):
            for kind, items in (("clone", [(t, t) for t in lines]), ("clone_challenge", [(p, f"Sure. {s}. {s}.") for p, s in chals])):
                for n, (text, spoken) in enumerate(items):
                    out = d / kind / g / f"{n:02d}.wav"
                    if out.exists():
                        if str(out.relative_to(args.data)) not in manifest["files"]:
                            manifest["files"][str(out.relative_to(args.data))] = {
                                "generator": g, "kind": kind, "text": text, "spoken": spoken, "reference": str(Path(ref).relative_to(args.data)),
                                "speaker": d.name, "partition": "final", "sha256_16": sha(out), "recorded_after_the_fact": True}
                        continue
                    if g == "yourtts":
                        wav = gens["yourtts"].tts(spoken, speaker_wav=ref, language="en")
                        sr = gens["yourtts"].synthesizer.output_sample_rate
                    else:
                        src = gens["lj_vits"].tts(spoken)
                        src_path = args.data / "_tmp_src.wav"
                        sf.write(src_path, np.asarray(src, dtype=np.float32), gens["lj_vits"].synthesizer.output_sample_rate)
                        wav = gens["freevc"].voice_conversion(source_wav=str(src_path), target_wav=ref)
                        sr = gens["freevc"].output_sample_rate
                    write(out, wav, sr)
                    manifest["files"][str(out.relative_to(args.data))] = {
                        "generator": g, "kind": kind, "text": text, "spoken": spoken, "reference": str(Path(ref).relative_to(args.data)),
                        "speaker": d.name, "partition": "final", "sha256_16": sha(out)}
        save()
        print(f"[{i + 1}/{len(targets)}] {d.name} {time.time() - t0:.0f}s", flush=True)
    (args.data / "_tmp_src.wav").unlink(missing_ok=True)
    print("done")


if __name__ == "__main__":
    main()
