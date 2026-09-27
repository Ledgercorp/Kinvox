"""Assemble an evaluation set in the layout scripts/eval_matching.py expects.

Layout (all audio any libsndfile/librosa-readable format):

    eval_data/
      speakers/<speaker>/enroll/*     genuine speech used to build the voiceprint
      speakers/<speaker>/bonafide/*   genuine speech trials          -> A (self) / B (others)
      speakers/<speaker>/clone/*      AI clones targeting <speaker>  -> C (self) / D (others)
      speakers/<speaker>/replay/*     genuine speech re-recorded through a loudspeaker (optional)
      synthetic/*                     AI voices not targeting any enrolled speaker -> D
      SOURCES.json                    where every file came from and its licence

A speaker folder without enroll/ contributes only impostor (B) trials.

Sources wired up here:
  --resemblyzer DIR   a checkout of github.com/resemble-ai/Resemblyzer. Uses its
                      LibriSpeech samples (CC BY 4.0, real read speech) and its
                      donald_trump real/fake clips (12 real speech excerpts, 6 YouTube
                      voice clones of varying quality; licence of the clips is not
                      stated, so they are used for local evaluation only and never
                      committed).
  --espeak            toy formant-synthesis voices via espeakng_loader (pip). These are
                      NOT neural clones; they only exercise the synthetic pipeline.

Add your own data by dropping files into the same layout, e.g. consented family
recordings in speakers/<name>/bonafide and clones of them in speakers/<name>/clone.
"""

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf


def _write(path: Path, wav: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, wav, sr)


def add_librispeech(src: Path, out: Path, sources: list, enroll_seconds: float = 14.0) -> None:
    import librosa

    for spk_dir in sorted(p for p in (src / "librispeech_test-other").iterdir() if p.is_dir()):
        spk = f"ls-{spk_dir.name}"
        files = sorted(spk_dir.glob("*.flac"))
        enroll, used = [], 0
        while used < len(files) and sum(len(e) for e in enroll) / 16000 < enroll_seconds:
            enroll.append(librosa.load(files[used], sr=16000)[0])
            used += 1
        _write(out / "speakers" / spk / "enroll" / "enroll.wav", np.concatenate(enroll)[: int(enroll_seconds * 16000)], 16000)
        for f in files[used:]:
            dst = out / "speakers" / spk / "bonafide" / f.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst)
        sources.append({"speaker": spk, "source": "LibriSpeech test-other via Resemblyzer repo", "license": "CC BY 4.0"})

    for f in sorted((src / "librispeech_train-clean-100").rglob("*.flac")):
        spk = f"lstr-{f.stem.split('-')[0]}"
        dst = out / "speakers" / spk / "bonafide" / f.name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(f, dst)
    sources.append({"speaker": "lstr-*", "source": "LibriSpeech train-clean-100 via Resemblyzer repo (1 utterance each)", "license": "CC BY 4.0"})


def add_clone_set(src: Path, out: Path, sources: list) -> None:
    import librosa

    base = src / "donald_trump"
    real = sorted((base / "real").glob("*.mp3"))
    spk = out / "speakers" / "dt"
    # Enrollment: 8 s from each of the first two real clips, mirroring a 15 s consent recording.
    enroll = np.concatenate([librosa.load(f, sr=16000, duration=8.0)[0] for f in real[:2]])
    _write(spk / "enroll" / "enroll.wav", enroll, 16000)
    for f in real[2:]:
        (spk / "bonafide").mkdir(parents=True, exist_ok=True)
        shutil.copy(f, spk / "bonafide" / f.name)
    for f in sorted((base / "fake").glob("*.mp3")):
        (spk / "clone").mkdir(parents=True, exist_ok=True)
        shutil.copy(f, spk / "clone" / f.name)
    sources.append({
        "speaker": "dt",
        "source": "Resemblyzer repo audio_data/donald_trump: real speech excerpts and YouTube voice clones (circa 2019)",
        "license": "unstated; local evaluation only, do not redistribute",
    })


def add_espeak(out: Path, sources: list) -> None:
    import ctypes

    import espeakng_loader as E

    lib = ctypes.CDLL(E.get_library_path())
    CB = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_short), ctypes.c_int, ctypes.c_void_p)
    buf: list = []

    @CB
    def cb(wav, n, ev):
        if n > 0:
            buf.append(np.ctypeslib.as_array(wav, shape=(n,)).copy())
        return 0

    sr = lib.espeak_Initialize(1, 500, E.get_data_path().encode(), 0)
    lib.espeak_SetSynthCallback(cb)
    lines = [
        "Hi grandma, it's me. I'm in trouble and I need you to send money right away.",
        "Mom, I've been in an accident and the lawyer says I need bail money today.",
        "Please don't tell dad, I lost my phone and I'm calling from a friend's number.",
    ]
    voices = [("en+f3", 165, 60), ("en-us+m1", 175, 35), ("en+f5", 150, 75), ("en+m3", 160, 45),
              ("en-us+f2", 170, 65), ("en+m7", 155, 30)]
    for vi, (voice, rate, pitch) in enumerate(voices):
        for li, text in enumerate(lines):
            buf.clear()
            lib.espeak_SetVoiceByName(voice.encode())
            lib.espeak_SetParameter(1, rate, 0)
            lib.espeak_SetParameter(3, pitch, 0)
            t = text.encode()
            lib.espeak_Synth(t, len(t) + 1, 0, 0, 0, 0x1000, None, None)
            lib.espeak_Synchronize()
            _write(out / "synthetic" / f"espeak-v{vi}-l{li}.wav", np.concatenate(buf).astype(np.float32) / 32768, sr)
    sources.append({"speaker": None, "source": "espeak-ng formant synthesis (toy, not a neural clone)", "license": "generated"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path("eval_data"))
    ap.add_argument("--resemblyzer", type=Path, help="path to a Resemblyzer repo checkout")
    ap.add_argument("--espeak", action="store_true")
    args = ap.parse_args()

    sources: list = []
    if args.resemblyzer:
        add_librispeech(args.resemblyzer / "audio_data", args.out, sources)
        add_clone_set(args.resemblyzer / "audio_data", args.out, sources)
    if args.espeak:
        add_espeak(args.out, sources)
    (args.out / "SOURCES.json").write_text(json.dumps(sources, indent=2))
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
