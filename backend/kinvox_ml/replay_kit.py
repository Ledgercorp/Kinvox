"""Physical replay collection kit. It prepares and checks recordings; it never creates them.

Kinvox has no replay recordings, so REPLAY_UNKNOWN stays a blocker (docs/REPLAY.md). This kit
turns the collection protocol into files an owner can follow with ordinary devices:

    python -m kinvox_ml.replay_kit plan  --out replay_kit/ [--clips 12] [--chains 3]
        writes playlist/<n>.wav (genuine and clone sources, level-normalised, 1 s lead-in),
        sheet.csv (one row per source x chain, to fill in while recording) and README.txt

    python -m kinvox_ml.replay_kit ingest --kit replay_kit/ --recordings <dir> --root <eval tree>
        checks every filled row (recording exists, decodes, 16 kHz-resamplable, not a byte
        copy of its source, duration within 50 %-300 % of the source), then copies it into
        <root>/speakers/<spk>/replay[_clone]/ and records device, room and chain per file in
        <root>/MANIFEST.json files[*].replay, which scripts/eval_matching.py reads for R7/R8/R11.

Sources come from the development corpus only (TRAIN/CALIB speakers). A replay collection is its
own evaluation root with its own PARTITION.json; nothing here touches the Phase 5 final set.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from .audio import SR, load, peak_normalise, trim_silence

SHEET_FIELDS = ["row", "playlist_file", "source_kind", "speaker", "source_sha256", "chain_id", "playback_device", "room",
                "capture_device", "distance_cm", "recording_file", "notes"]
DEFAULT_CHAINS = [
    {"chain_id": "A", "hint": "phone on speakerphone, flat on a table, second phone recording from 50 cm"},
    {"chain_id": "B", "hint": "laptop speakers into a phone held at ear distance"},
    {"chain_id": "C", "hint": "car or Bluetooth speaker into a phone on the dashboard"},
]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def plan(out: Path, clips: int = 12, chains: int = 3, seed: int = 0) -> Path:
    from . import manifest

    recs = manifest.load(splits={"train", "calib"})
    rng = np.random.default_rng(seed)
    bona = [r for r in recs if r["label"] == "bonafide" and r.get("speaker")]
    clones = [r for r in recs if r["label"] == "spoof" and r.get("kind") == "clone" and r.get("speaker")]
    pick = [("genuine", bona[i]) for i in rng.choice(len(bona), size=min(clips, len(bona)), replace=False)]
    pick += [("clone", clones[i]) for i in rng.choice(len(clones), size=min(clips, len(clones)), replace=False)]
    (out / "playlist").mkdir(parents=True, exist_ok=True)
    rows = []
    for n, (kind, r) in enumerate(pick):
        wav = peak_normalise(trim_silence(load(r["path"])))
        dst = out / "playlist" / f"{n:03d}.wav"
        sf.write(dst, np.concatenate([np.zeros(SR, np.float32), wav]), SR)
        for c in DEFAULT_CHAINS[:chains]:
            rows.append({"row": len(rows), "playlist_file": dst.name, "source_kind": kind, "speaker": r["speaker"],
                         "source_sha256": _sha(dst), "chain_id": c["chain_id"], "playback_device": "", "room": "", "capture_device": "",
                         "distance_cm": "", "recording_file": "", "notes": ""})
    with open(out / "sheet.csv", "w", newline="") as f:
        w = csv.DictWriter(f, SHEET_FIELDS)
        w.writeheader()
        w.writerows(rows)
    (out / "README.txt").write_text(
        "Kinvox replay collection\n\nFor every row of sheet.csv: play playlist/<file> through the chain, record it with the\n"
        "Kinvox app's recorder (or any phone voice recorder), save it under recordings/, and fill in\n"
        "playback_device, room, capture_device, distance_cm and recording_file.\nChains:\n"
        + "".join(f"  {c['chain_id']}: {c['hint']}\n" for c in DEFAULT_CHAINS[:chains])
        + "\nDo not edit, trim or denoise recordings. Keep the room quiet but real. At least 100 recordings\n"
          "over at least 3 chains per category are needed before rows R7, R8 and R11 can be measured.\n")
    return out / "sheet.csv"


class IngestError(ValueError):
    pass


def check_row(row: dict, kit: Path, recordings: Path) -> Path:
    if not row.get("recording_file"):
        raise IngestError(f"row {row['row']}: no recording_file")
    for k in ("playback_device", "room", "capture_device"):
        if not row.get(k):
            raise IngestError(f"row {row['row']}: {k} not filled in")
    rec = recordings / row["recording_file"]
    src = kit / "playlist" / row["playlist_file"]
    if not rec.exists():
        raise IngestError(f"row {row['row']}: {rec} missing")
    if _sha(src) != row["source_sha256"]:
        raise IngestError(f"row {row['row']}: playlist file changed since the sheet was written")
    if _sha(rec) == row["source_sha256"]:
        raise IngestError(f"row {row['row']}: recording is a byte copy of the source, not a re-recording")
    try:
        y = load(str(rec))
    except Exception as exc:
        raise IngestError(f"row {row['row']}: unreadable ({exc})") from exc
    d_src, d_rec = sf.info(src).duration, len(y) / SR
    if not 0.5 * d_src <= d_rec <= 3.0 * d_src:
        raise IngestError(f"row {row['row']}: duration {d_rec:.1f}s vs source {d_src:.1f}s")
    return rec


def ingest(kit: Path, recordings: Path, root: Path) -> dict:
    rows = list(csv.DictReader(open(kit / "sheet.csv")))
    man_p = root / "MANIFEST.json"
    man = json.loads(man_p.read_text()) if man_p.exists() else {"files": {}}
    ok, errors = 0, []
    for row in rows:
        if not row.get("recording_file"):
            continue
        try:
            rec = check_row(row, kit, recordings)
        except IngestError as exc:
            errors.append(str(exc))
            continue
        spk_dir = row["speaker"].replace(":", "_")
        sub = "replay" if row["source_kind"] == "genuine" else "replay_clone"
        rel = Path("speakers") / spk_dir / sub / f"{row['chain_id']}_{int(row['row']):04d}{rec.suffix}"
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(rec, root / rel)
        man["files"][str(rel)] = {"category": "E" if sub == "replay" else "F", "kind": sub, "target": row["speaker"],
                                  "sha256_16": _sha(root / rel)[:16], "source_sha256": row["source_sha256"],
                                  "replay": {k: row[k] for k in ("chain_id", "playback_device", "room", "capture_device", "distance_cm")}}
        ok += 1
    man_p.write_text(json.dumps(man, indent=1))
    chains = {v["replay"]["chain_id"] for v in man["files"].values() if "replay" in v}
    return {"ingested": ok, "errors": errors, "chains": sorted(chains)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "ingest"])
    ap.add_argument("--out", type=Path)
    ap.add_argument("--kit", type=Path)
    ap.add_argument("--recordings", type=Path)
    ap.add_argument("--root", type=Path)
    ap.add_argument("--clips", type=int, default=12)
    ap.add_argument("--chains", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "plan":
        print(plan(a.out, a.clips, a.chains))
    else:
        print(json.dumps(ingest(a.kit, a.recordings, a.root), indent=1))


if __name__ == "__main__":
    main()
