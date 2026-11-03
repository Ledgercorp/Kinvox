"""EARS (CC BY-NC 4.0): Phase 6 FINAL genuine domain only (never training, never calibration).
Per speaker: 2 freeform (spontaneous) files and 4 read sentences, resampled to 16 kHz mono.

    python -m kinvox_ml.p6.acquire_ears /home/user/p6data/ears
"""

from __future__ import annotations

import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from .rangezip import open_remote_zip

URL = "https://github.com/facebookresearch/ears_dataset/releases/download/dataset/{spk}.zip"


def pick(names: list[str], spk: str) -> list[str]:
    key = lambda n: hashlib.sha256(f"kinvox-p6-ears:{n}".encode()).hexdigest()
    free = sorted([n for n in names if "freeform_speech" in n], key=key)[:2]
    sent = sorted([n for n in names if "/sentences_" in n and "whisper" not in n and "fast" not in n and "slow" not in n], key=key)[:4]
    return free + sent


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    meta_p = out / "meta.jsonl"
    done = {json.loads(l)["speaker"] for l in meta_p.read_text().splitlines()} if meta_p.exists() else set()
    for i in range(1, 108):
        spk = f"p{i:03d}"
        if spk in done:
            continue
        try:
            z = open_remote_zip(URL.format(spk=spk))
            names = [n for n in z.namelist() if n.endswith(".wav")]
            for n in pick(names, spk):
                raw = z.read(n)
                x, sr = sf.read(io.BytesIO(raw), dtype="float32")
                if x.ndim > 1:
                    x = x.mean(1)
                y = resample_poly(x, 1, 3) if sr == 48000 else x
                dst = out / spk / Path(n).name
                dst.parent.mkdir(parents=True, exist_ok=True)
                sf.write(dst, y.astype(np.float32), 16000, subtype="PCM_16")
                with open(meta_p, "a") as f:
                    f.write(json.dumps({"speaker": spk, "file": str(dst.relative_to(out)), "member": n, "source_sha256": hashlib.sha256(raw).hexdigest(),
                                        "style": "freeform" if "freeform" in n else "read", "seconds": round(len(y) / 16000, 2)}) + "\n")
            print(spk, flush=True)
        except Exception as exc:  # keep going; the gap is visible in meta.jsonl
            print(spk, "FAILED", exc, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
