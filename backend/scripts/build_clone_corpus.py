"""Generate neural voice clones of the evaluation speakers (category C), clones of
other speakers and unrelated synthetic voices (D), and clones speaking challenge
phrases (real-time clone scenario). Runs in the TTS environment, not the app's:

    /path/to/ttsvenv/bin/python -m scripts.build_clone_corpus eval_data --models /path/to/tts_models/x

Generators (all fetched from GitHub releases, hashes in docs/DATASETS.md):
  yourtts   Coqui YourTTS, zero-shot TTS cloning from a reference clip (CC BY-NC-ND 4.0: local
            evaluation only; generated audio is never committed or shipped)
  freevc    Coqui FreeVC24, voice conversion: a VITS utterance converted to the target voice (MIT)
  vctk_vits Coqui VITS trained on VCTK, 109 speakers, no cloning (Apache-2.0): category D
  lj_vits   Coqui VITS trained on LJSpeech, single speaker (Apache-2.0): D and FreeVC source

Partition discipline (docs/SECURITY_BAR.md): speakers are assigned to train / calib / final by
scripts.partition. Clones for the *final* fold are made with a generator family the calibration
fold never sees (FreeVC, voice conversion) as well as with the calibration generator (YourTTS), so
the report can show "unseen generator" and "seen generator, unseen speaker" separately.

Output layout:
    speakers/<spk>/clone/<generator>/<n>.wav           C for <spk>, D for everyone else
    speakers/<spk>/clone_challenge/<generator>/<n>.wav clone saying a challenge phrase; text in MANIFEST
    synthetic/<generator>/<n>.wav                      D, no enrolled target
    MANIFEST.json                                       text, generator, reference, partition for every file
"""

import argparse
import glob
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.partition import partition_of  # noqa: E402

SCAM_LINES = [
    "Hi grandma, it's me. I'm in trouble and I need you to send money right away, please don't tell mom.",
    "Mom, I've been in an accident and the lawyer says I need bail money today.",
    "Dad, I lost my phone, I'm calling from a friend's number. Can you read me the code they just texted you?",
    "Listen, I don't have much time. Just buy the gift cards and send me the numbers on the back.",
    "It's me. I'm at the hospital and they won't treat me until the deposit is paid.",
    "Please, I'm begging you, wire it now and I'll explain everything when I get home.",
]

CHALLENGE_WORDS = "apple bridge candle dragon eagle forest garden hammer island jacket kitchen ladder market needle ocean pencil rabbit river school table tiger window yellow doctor".split()


def challenge_phrase(rng: np.random.Generator) -> str:
    w = rng.choice(CHALLENGE_WORDS, 3, replace=False)
    return f"{w[0]} {w[1]} {w[2]} {rng.integers(10, 99)}"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def load_generators(models: Path):
    from TTS.api import TTS

    def find(name, fname):
        return glob.glob(str(models / name / "**" / fname), recursive=True)[0]

    t = time.time()
    gens = {}
    gens["yourtts"] = TTS(model_path=find("tts_models--multilingual--multi-dataset--your_tts", "model_file.pth"),
                          config_path=find("tts_models--multilingual--multi-dataset--your_tts", "config.json"), progress_bar=False)
    gens["lj_vits"] = TTS(model_path=find("tts_models--en--ljspeech--vits", "model_file.pth"),
                          config_path=find("tts_models--en--ljspeech--vits", "config.json"), progress_bar=False)
    gens["vctk_vits"] = TTS(model_path=find("tts_models--en--vctk--vits", "model_file.pth"),
                            config_path=find("tts_models--en--vctk--vits", "config.json"), progress_bar=False)
    from TTS.utils.synthesizer import Synthesizer

    gens["freevc"] = Synthesizer(vc_checkpoint=find("voice_conversion_models--multilingual--vctk--freevc24", "model.pth"),
                                 vc_config=find("voice_conversion_models--multilingual--vctk--freevc24", "config.json"), use_cuda=False)
    print(f"loaded generators in {time.time() - t:.0f}s", file=sys.stderr)
    return gens


def write(path: Path, wav, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wav = np.asarray(wav, dtype=np.float32)
    peak = np.max(np.abs(wav)) or 1.0
    sf.write(path, wav / peak * 0.8, sr)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", type=Path)
    ap.add_argument("--models", type=Path, required=True)
    ap.add_argument("--lines-per-speaker", type=int, default=6)
    ap.add_argument("--challenges-per-speaker", type=int, default=3)
    ap.add_argument("--extra-targets", type=int, default=28, help="single-utterance speakers to promote to clone targets")
    args = ap.parse_args()

    manifest_path = args.data / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"files": {}}
    gens = load_generators(args.models)
    rng = np.random.default_rng(20260924)

    # Clone targets: every speaker with an enroll/ folder. Promote long single-utterance speakers:
    # first 8 s become enrollment, the rest a genuine trial.
    spk_dirs = sorted(p for p in (args.data / "speakers").iterdir() if p.is_dir())
    promoted = 0
    for d in spk_dirs:
        if (d / "enroll").exists() or promoted >= args.extra_targets:
            continue
        clips = sorted((d / "bonafide").glob("*"))
        if len(clips) != 1:
            continue
        info = sf.info(clips[0])
        if info.duration < 13.0:
            continue
        wav, sr = sf.read(clips[0], dtype="float32")
        cut = int(8.0 * sr)
        write(d / "enroll" / "enroll.wav", wav[:cut], sr)
        write(d / "bonafide" / (clips[0].stem + "_rest.wav"), wav[cut:], sr)
        clips[0].unlink()
        promoted += 1
    print(f"promoted {promoted} single-utterance speakers to clone targets", file=sys.stderr)

    targets = [d for d in spk_dirs if (d / "enroll").exists()]
    print(f"{len(targets)} clone targets", file=sys.stderr)

    def record(path: Path, **meta):
        manifest["files"][str(path.relative_to(args.data))] = {**meta, "sha256_16": sha(path)}

    t0 = time.time()
    for i, d in enumerate(targets):
        spk = d.name
        part = partition_of(spk)
        ref = str(sorted((d / "enroll").glob("*"))[0])
        # Which generators clone this speaker: calib fold -> yourtts only (the generator thresholds are
        # derived on); final fold -> both, so "unseen generator" (freevc) and "seen generator" are separable.
        # train fold -> both too (reserved for model development).
        gen_names = ["yourtts"] if part == "calib" else ["yourtts", "freevc"]
        lines = [SCAM_LINES[(i + k) % len(SCAM_LINES)] for k in range(args.lines_per_speaker)]
        chals = [challenge_phrase(rng) for _ in range(args.challenges_per_speaker)]
        for g in gen_names:
            for kind, texts in (("clone", lines), ("clone_challenge", chals)):
                for n, text in enumerate(texts):
                    out = d / kind / g / f"{n:02d}.wav"
                    if out.exists():
                        continue
                    if g == "yourtts":
                        wav = gens["yourtts"].tts(text, speaker_wav=ref, language="en")
                        sr = gens["yourtts"].synthesizer.output_sample_rate
                    else:  # freevc: LJSpeech VITS says the text, FreeVC converts it to the target voice
                        src = gens["lj_vits"].tts(text)
                        src_path = args.data / "_tmp_src.wav"
                        sf.write(src_path, np.asarray(src, dtype=np.float32), gens["lj_vits"].synthesizer.output_sample_rate)
                        wav = gens["freevc"].voice_conversion(source_wav=str(src_path), target_wav=ref)
                        sr = gens["freevc"].output_sample_rate
                    write(out, wav, sr)
                    record(out, category="C", kind=kind, generator=g, text=text, target=spk, reference=Path(ref).name, partition=part)
        print(f"  [{i + 1}/{len(targets)}] {spk} ({part}) {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    (args.data / "_tmp_src.wav").unlink(missing_ok=True)

    # D: unrelated synthetic voices (no enrolled target).
    vctk = gens["vctk_vits"]
    speakers = list(vctk.speakers)[:24]
    for si, sp in enumerate(speakers):
        for n in range(3):
            out = args.data / "synthetic" / "vctk_vits" / f"{si:02d}_{n}.wav"
            if out.exists():
                continue
            text = SCAM_LINES[(si + n) % len(SCAM_LINES)]
            write(out, vctk.tts(text, speaker=sp), vctk.synthesizer.output_sample_rate)
            record(out, category="D", generator="vctk_vits", text=text, speaker=sp, partition="final")
    for n, text in enumerate(SCAM_LINES):
        out = args.data / "synthetic" / "lj_vits" / f"{n:02d}.wav"
        if out.exists():
            continue
        write(out, gens["lj_vits"].tts(text), gens["lj_vits"].synthesizer.output_sample_rate)
        record(out, category="D", generator="lj_vits", text=text, partition="final")

    manifest["generators"] = {
        "yourtts": {"source": "github.com/coqui-ai/TTS release v0.10.1_models", "license": "CC BY-NC-ND 4.0", "kind": "zero-shot TTS cloning (VITS-based, 2022)"},
        "freevc": {"source": "github.com/coqui-ai/TTS release v0.13.0_models", "license": "MIT", "kind": "voice conversion (WavLM-based, 2022)"},
        "vctk_vits": {"source": "github.com/coqui-ai/TTS release v0.6.1_models", "license": "Apache-2.0", "kind": "multi-speaker TTS, no cloning"},
        "lj_vits": {"source": "github.com/coqui-ai/TTS release v0.6.1_models", "license": "Apache-2.0", "kind": "single-speaker TTS"},
    }
    manifest_path.write_text(json.dumps(manifest, indent=1))
    print(f"done: {len(manifest['files'])} generated files in {time.time() - t0:.0f}s", file=sys.stderr)


if __name__ == "__main__":
    main()
