"""Phase 6 genuine-speech records with first-class corpus labels.

    python -m kinvox_ml.p6.genuine build      # materialises grouped utterances, writes p6_data/genuine.jsonl

Every record carries: corpus, speaker, domain, device, native_sr, channel, style, language,
license, commercial_safe, split, source_sha256, and path (16 kHz mono wav).

Short-word and digit corpora are grouped into multi-second utterances of ONE speaker (never two
speakers in one utterance), with 150 ms of silence between items; the grouping is deterministic.
"""

from __future__ import annotations

import collections
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from ..audio import SR, load, trim_silence
from ..manifest import real_clips
from ..registry import BACKEND
from . import provenance
from .registry6 import CORPORA6, speaker_split

RAW = Path("/home/user/p6data")
OUT = BACKEND / "p6_data"
GROUPED = OUT / "grouped"
GAP = np.zeros(int(0.15 * SR), np.float32)


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def _key(salt: str, x: str) -> str:
    return hashlib.sha256(f"{salt}:{x}".encode()).hexdigest()


def _group(corpus: str, speaker: str, files: list[Path], per: int, n_utts: int) -> list[tuple[Path, list[Path]]]:
    files = sorted(files, key=lambda f: _key(f"kinvox-p6-group-{corpus}", f.name))
    out = []
    for u in range(min(n_utts, len(files) // per)):
        parts = files[u * per:(u + 1) * per]
        dst = GROUPED / corpus / speaker / f"u{u:02d}.wav"
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            segs = []
            for f in parts:
                segs += [trim_silence(load(str(f)), top_db=30), GAP]
            sf.write(dst, np.concatenate(segs).astype(np.float32), SR, subtype="PCM_16")
        out.append((dst, parts))
    return out


def _rec(corpus, speaker, path, domain, device, native_sr, style, source_files, libri_p5=None, **extra):
    lic = provenance.get(CORPORA6[corpus][2])
    return {"label": "bonafide", "corpus": corpus, "speaker": f"{corpus}:{speaker}", "path": str(path), "domain": domain,
            "device": device, "native_sr": native_sr, "channel": "direct", "style": style, "language": "en",
            "license": lic.license, "commercial_safe": lic.commercial_safe,
            "split": speaker_split(corpus, str(speaker), libri_p5),
            "source_sha256": [_sha(f) for f in source_files], "clip_id": _sha(path)[:16], **extra}


def speech_commands() -> list[dict]:
    by = collections.defaultdict(list)
    for f in (RAW / "speech_commands").rglob("*.wav"):
        by[f.name.split("_")[0]].append(f)
    recs = []
    for spk, fs in sorted(by.items()):
        for dst, parts in _group("speech_commands", spk, fs, 4, 10):
            recs.append(_rec("speech_commands", spk, dst, "own-device-browser", "unknown consumer device (phone/laptop)", 16000, "isolated-words",
                             parts, words=[p.parent.name for p in parts]))
    return recs


def audiomnist() -> list[dict]:
    meta = json.loads((RAW / "audiomnist" / "audioMNIST_meta.txt").read_text())
    recs = []
    for d in sorted((RAW / "audiomnist" / "data").iterdir()):
        fs = sorted(d.glob("*.wav"))
        m = meta.get(d.name, {})
        for dst, parts in _group("audiomnist", d.name, fs, 6, 10):
            recs.append(_rec("audiomnist", d.name, dst, "office-mic", f"single microphone, room {m.get('recordingroom')}", 48000, "digit-string",
                             parts, age=m.get("age"), gender=m.get("gender"), accent=m.get("accent"), native=m.get("native speaker")))
    return recs


def fsdd() -> list[dict]:
    by = collections.defaultdict(list)
    for f in (RAW / "fsdd_repo" / "recordings").glob("*.wav"):
        by[f.stem.split("_")[1]].append(f)
    recs = []
    for spk, fs in sorted(by.items()):
        for dst, parts in _group("fsdd", spk, fs, 6, 40):
            recs.append(_rec("fsdd", spk, dst, "8khz-recording", "unknown microphone, 8 kHz", 8000, "digit-string", parts))
    return recs


def phase5_real(libri_p5: dict[str, str]) -> list[dict]:
    recs = []
    for r in real_clips():
        corpus = "vctk56" if r["source"] == "vctk56" else "librispeech"
        spk = r["speaker"].split(":", 1)[1]
        p = Path(r["path"])
        recs.append(_rec(corpus, spk, p, "studio-read" if corpus == "vctk56" else "audiobook-read",
                         "studio microphone" if corpus == "vctk56" else "LibriVox volunteer microphone", 16000 if corpus == "vctk56" else 16000,
                         "read", [p], libri_p5, kind=r.get("kind")))
    return recs


def crema_d() -> list[dict]:
    demo = {}
    for line in (RAW / "crema_d" / "VideoDemographics.csv").read_text().splitlines()[1:]:
        a = [x.strip('"') for x in line.split(",")]
        demo[a[0]] = {"age": a[1], "gender": a[2]}
    recs = []
    for f in sorted((RAW / "crema_d").glob("*.wav")):
        actor, sent, emo, lvl = f.stem.split("_")
        recs.append(_rec("crema_d", actor, f, "acted-emotional", "studio microphone (sound booth)", 16000, "acted-read", [f],
                         sentence=sent, emotion=emo, level=lvl, **demo.get(actor, {})))
    return recs


def ears() -> list[dict]:
    recs = []
    meta = RAW / "ears" / "meta.jsonl"
    for line in meta.read_text().splitlines() if meta.exists() else []:
        m = json.loads(line)
        f = RAW / "ears" / m["file"]
        if f.exists():
            recs.append(_rec("ears", m["speaker"], f, "anechoic-studio", "studio microphone, anechoic room (48 kHz)", 48000,
                             "spontaneous" if m["style"] == "freeform" else "read", [f], member=m["member"]))
    return recs


VOICES_RE = re.compile(r"Lab41-SRI-VOiCES-(?P<room>rm\d)-(?P<dist>[a-z]+)-sp(?P<spk>\d+)-ch(?P<ch>\d+)-sg(?P<sg>\d+)-(?P<mic>mc\d+)-(?P<mtype>[a-z]+)-(?P<mpos>[a-z]+)-dg(?P<deg>\d+)")
VOICES_SRC_RE = re.compile(r"Lab41-SRI-VOiCES-src-sp(?P<spk>\d+)-ch(?P<ch>\d+)-sg(?P<sg>\d+)")


def voices() -> list[dict]:
    """Source segments (bona fide, LibriSpeech speakers) and their physical replays (loudspeaker ->
    real room -> microphone). Replays are labelled kind='physical-replay', never 'bonafide'."""
    root = RAW / "voices" / "VOiCES_devkit"
    recs = []
    for f in sorted(root.rglob("*.wav")) if root.exists() else []:
        m = VOICES_RE.search(f.name)
        s = VOICES_SRC_RE.search(f.name)
        if s and "source-16k" in str(f):
            r = _rec("voices", s["spk"], f, "audiobook-read (VOiCES source)", "LibriVox volunteer microphone", 16000, "read", [f],
                     segment=f"{s['spk']}-{s['ch']}-{s['sg']}")
            r["kind"] = "voices-source"
            recs.append(r)
        elif m and "/speech/" in str(f):
            r = _rec("voices", m["spk"], f, "loudspeaker-room-replay", f"{m['mic']} {m['mtype']}-{m['mpos']} in {m['room']}", 16000, "read", [f],
                     segment=f"{m['spk']}-{m['ch']}-{m['sg']}", room=m["room"], distractor=m["dist"], mic=m["mic"], angle=int(m["deg"]))
            r["label"], r["kind"] = "replay", "physical-replay"
            recs.append(r)
    return recs


def _previous(corpus: str) -> list[dict]:
    """Records from the previous build, used when a corpus's raw download was deleted after
    grouping (the grouped utterances and the source hashes are kept)."""
    p = OUT / "genuine.jsonl"
    if not p.exists():
        return []
    return [r for r in map(json.loads, p.read_text().splitlines()) if r.get("corpus") == corpus and Path(r["path"]).exists()]


def _or_previous(corpus: str, raw: Path, fn) -> list[dict]:
    return fn() if raw.exists() else _previous(corpus)


def build() -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    libri_p5 = json.loads((BACKEND / "kinvox_ml" / "partitions" / "speakers_v1.json").read_text())
    libri_p5 = libri_p5.get("speakers", libri_p5)
    recs = (phase5_real(libri_p5) + _or_previous("speech_commands", RAW / "speech_commands", speech_commands)
            + _or_previous("audiomnist", RAW / "audiomnist" / "data", audiomnist) + fsdd() + voices() + crema_d() + ears())
    seen, uniq = set(), []
    for r in recs:
        if r["clip_id"] not in seen:
            seen.add(r["clip_id"])
            uniq.append(r)
    p = OUT / "genuine.jsonl"
    p.write_text("\n".join(json.dumps(r, sort_keys=True) for r in uniq) + "\n")
    c = collections.Counter((r["corpus"], r["split"], r["label"]) for r in uniq)
    for k, v in sorted(c.items()):
        print(k, v)
    return p


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        print(build())
