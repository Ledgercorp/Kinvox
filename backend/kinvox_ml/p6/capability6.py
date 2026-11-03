"""Target-speaker capability check for attack generators (methodology audit).

    python -m kinvox_ml.p6.capability6 vqmivc|triaan_vc [--pairs 8]

Question: given reference audio of a target speaker, does the generator produce speech in THAT
speaker's identity? Protocol (fixed before any result):
  * TRAIN speakers only (VCTK56 / LibriSpeech natural speech): source speaker != target speaker;
    references = the target's three `ref` clips, the similarity anchor = a held-out `trial` clip;
  * audio stays in memory; nothing is written, nothing is scored by a countermeasure;
  * similarity by Resemblyzer (a speaker model Kinvox does not use for decisions); CAM++ as a
    second opinion; kNN-VC on the same pairs as the positive control.
Pass: Resemblyzer puts >= 80 % of outputs closer to the target than to the source AND the mean
gain over the source-target similarity is >= 0.10.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

SR = 16000
OUT = Path(__file__).resolve().parents[3] / "docs" / "eval" / "phase6" / "generator_capability.json"


def _pairs(n: int):
    from ..audio import load, trim_silence
    from .gen6 import genuine, roles

    ro = roles([r for r in genuine("train") if r["corpus"] in ("vctk56", "librispeech")])
    spks = sorted([s for s in ro if len(ro[s]["ref"]) >= 2 and len(ro[s]["trial"]) >= 1],
                  key=lambda s: hashlib.sha256(f"kinvox-p6-vqcheck:{s}".encode()).hexdigest())[: 2 * n]
    for i in range(n):
        s, t = spks[2 * i], spks[2 * i + 1]
        yield (s, t, trim_silence(load(ro[s]["trial"][0]["path"]))[: 6 * SR], [trim_silence(load(r["path"])) for r in ro[t]["ref"]],
               trim_silence(load(ro[t]["trial"][0]["path"])))


def check(converter, name: str, n: int = 8, control: bool = True) -> dict:
    from resemblyzer import VoiceEncoder, preprocess_wav

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from app.voice import SherpaSpeakerEmbedder

    rsz, cam = VoiceEncoder("cpu"), SherpaSpeakerEmbedder("campplus-voxceleb", 2)
    E = lambda w: (rsz.embed_utterance(preprocess_wav(w, source_sr=SR)), cam.embed(w, SR).vector)
    cos = lambda a, b: float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))
    knn = None
    if control:
        from ..attacks.zoo import KnnVC

        knn = KnnVC()
    rows = []
    for s, t, src, refs, anchor in _pairs(n):
        es, et = E(src), E(anchor)
        r = {"source": s, "target": t, "rsz_src_tgt": round(cos(es[0], et[0]), 4), "cam_src_tgt": round(cos(es[1], et[1]), 4)}
        outs = {name: converter._convert(src, refs)}
        if knn is not None:
            outs["knnvc_control"] = knn.synthesize(src, matching_set=refs).wav
        for g, y in outs.items():
            e = E(y)
            for j, m in ((0, "rsz"), (1, "cam")):
                r[f"{m}_{g}_tgt"], r[f"{m}_{g}_src"] = round(cos(e[j], et[j]), 4), round(cos(e[j], es[j]), 4)
        rows.append(r)

    def summ(g):
        out = {}
        for m in ("rsz", "cam"):
            t = np.array([r[f"{m}_{g}_tgt"] for r in rows]); s_ = np.array([r[f"{m}_{g}_src"] for r in rows]); b = np.array([r[f"{m}_src_tgt"] for r in rows])
            out[m] = {"closer_to_target": f"{int((t > s_).sum())}/{len(rows)}", "mean_out_target": round(float(t.mean()), 4),
                      "mean_out_source": round(float(s_.mean()), 4), "gain": round(float((t - b).mean()), 4)}
        k = int(out["rsz"]["closer_to_target"].split("/")[0])
        out["verdict"] = "reference-conversion-validated" if k >= 0.8 * len(rows) and out["rsz"]["gain"] >= 0.10 else "reference-conversion-not-demonstrated"
        return out

    res = {"generator": name, "speakers": "TRAIN only", "audio_kept": False, "cm_scored": False, "pairs": rows, "summary": summ(name)}
    if knn is not None:
        res["control_knnvc"] = summ("knnvc_control")
    return res


def record(res: dict) -> None:
    d = json.loads(OUT.read_text()) if OUT.exists() else {}
    d.setdefault("checks", {})[res["generator"]] = res
    OUT.write_text(json.dumps(d, indent=1))


if __name__ == "__main__":
    name = sys.argv[1]
    n = int(sys.argv[sys.argv.index("--pairs") + 1]) if "--pairs" in sys.argv else 8
    if name == "vqmivc":
        from .vqmivc6 import VQMIVC

        conv = VQMIVC()
    elif name == "triaan_vc":
        from .triaan6 import TriAAN

        conv = TriAAN()
    else:
        raise SystemExit(name)
    r = check(conv, name, n)
    record(r)
    print(json.dumps({k: v for k, v in r.items() if k != "pairs"}, indent=1))
