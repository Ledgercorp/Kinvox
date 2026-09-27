"""Speaker embeddings for Kinvox-CM evaluation, SASV and TitaNet calibration.

    python -m kinvox_ml.speaker.embed <bank_name>

Writes bank_<name>/{titanet,resemblyzer}.npy (N, D) aligned with the bank index, and
bank_<name>/enroll_{titanet,resemblyzer}.json: one enrolment vector per speaker.

Enrolment set (never used as a trial):
    LibriSpeech  the speaker's enroll/ files (only speakers that have them can be targets;
                 the others appear only as impostors)
    VCTK56       the speaker's first 4 utterances in file order (~10-12 s of speech)
Enrolment is clean audio, as in the product (a member records their voiceprint once).
"""

from __future__ import annotations

import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..audio import SR, load, trim_silence
from ..data import Bank
from ..manifest import real_clips

VCTK_ENROLL_UTTS = 4


def enrollment_files() -> dict[str, list[str]]:
    by = defaultdict(list)
    for r in real_clips():
        by[r["speaker"]].append(r)
    out = {}
    for spk, rs in by.items():
        if spk.startswith("librispeech:"):
            files = sorted(r["path"] for r in rs if r["kind"] == "enroll")
        else:
            files = sorted(r["path"] for r in rs)[:VCTK_ENROLL_UTTS]
        if files:
            out[spk] = files
    return out


def embedders():
    import sys as _s

    _s.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.voice import ResemblyzerEmbedder, SherpaSpeakerEmbedder

    return {"titanet": SherpaSpeakerEmbedder("titanet-large", 4), "resemblyzer": ResemblyzerEmbedder()}


def main(name: str) -> None:
    b = Bank(name)
    emb = embedders()
    enroll = enrollment_files()
    speakers_in_bank = {r["speaker"] for r in b.index if r.get("speaker")}
    # Only the windows a consumer reads are embedded (the rest stay NaN): the TRAIN bank's
    # train-val windows (SASV fitting) and, elsewhere, the first window of each clip and
    # condition (the speaker score of a trial, as in dev_report and final_eval).
    need = [i for i, r in enumerate(b.index) if (r.get("sub_split") == "train-val" if b.index[i]["split"] == "train" else r["window"] == 0)]
    import torch

    torch.set_num_threads(int(os.environ.get("KINVOX_EMBED_THREADS", "1")))
    for key, e in emb.items():
        if (b.dir / f"{key}.npy").exists() and (b.dir / f"enroll_{key}.json").exists():
            print(f"{key}: exists, skipped", flush=True)
            continue
        vecs = None
        for j, i in enumerate(need):
            v = e.embed(b.wav(i), SR).vector.astype(np.float32)
            if vecs is None:
                vecs = np.full((len(b), len(v)), np.nan, np.float32)
            vecs[i] = v
            if j % 500 == 0:
                print(f"  {key} {name}: {j}/{len(need)}", flush=True)
        np.save(b.dir / f"{key}.npy", vecs)
        ens = {}
        for spk in sorted(speakers_in_bank & set(enroll)):
            wav = np.concatenate([trim_silence(load(f)) for f in enroll[spk]])
            ens[spk] = {"vector": e.embed(wav, SR).vector.astype(float).tolist(), "files": [Path(f).name for f in enroll[spk]],
                        "seconds": round(len(wav) / SR, 2), "model": e.name}
        (b.dir / f"enroll_{key}.json").write_text(json.dumps(ens))
        print(f"{key}: {len(need)} of {len(b)} windows, {len(ens)} enrolments", flush=True)
    (b.dir / "enroll_files.json").write_text(json.dumps({s: [Path(f).name for f in fs] for s, fs in enrollment_files().items()}))


if __name__ == "__main__":
    main(sys.argv[1])
