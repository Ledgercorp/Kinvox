"""Phase 6 speaker verification: enrolment, embeddings and calibration research.

    python -m kinvox_ml.p6.speaker6 enrol                 # enrolment vectors, TRAIN (cohort) + CALIB speakers
    python -m kinvox_ml.p6.speaker6 embed calib|deveval   # TitaNet embedding of every bank row
    python -m kinvox_ml.p6.speaker6 study                 # -> docs/eval/phase6/speaker_calibration.json

Enrolment uses a speaker's three `enrol` clips (gen6.roles: first three by hash), clean, as in the
product. Those clips are never trials and never attacker references. Trials are the bank rows
of the same speakers under every Phase 6 channel condition.

Calibration methods compared (all fitted on calib-a speakers, reported on calib-b speakers, and
the reverse, so no speaker is scored by a threshold it helped fit):
    raw           cosine
    znorm         enrolment-side Z-norm against the cohort
    asnorm        adaptive symmetric normalisation, top-20 cohort (kinvox_ml.speaker.norm)
    asnorm_chan   AS-norm with a threshold per channel group
    qlogistic     logistic regression on [AS-norm score, test speech seconds, channel group one-hot]:
                  a quality-aware calibration; outputs a log-likelihood ratio
The cohort is TRAIN speakers' enrolment vectors only.
"""

from __future__ import annotations

import collections
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from ..audio import SR, load, trim_silence
from ..evaluation.metrics import rate, speaker_compromise
from ..registry import BACKEND
from ..speaker.norm import asnorm
from .bank6 import CACHE6, Bank6
from .gen6 import genuine, roles

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"
ENROL = CACHE6 / "enrol_titanet.json"
GROUPS = ("clean", "telephone", "voip", "noise", "room")
FAR_TARGETS = {"STANDARD": 0.01, "IDENTITY": 0.002, "GUARDIAN": 0.001}


def _embedder():
    sys.path.insert(0, str(BACKEND))
    from app.voice import SherpaSpeakerEmbedder

    return SherpaSpeakerEmbedder("titanet-large", int(os.environ.get("KINVOX_EMBED_THREADS", "2")))


def enrol(splits=("train", "calib")) -> Path:
    e = _embedder()
    out = json.loads(ENROL.read_text()) if ENROL.exists() else {}
    for split in splits:
        ro = roles([r for r in genuine(split) if r.get("kind") not in ("physical-replay", "voices-source")])
        for spk in sorted(ro):
            if spk in out or len(ro[spk]["enrol"]) < 3:
                continue
            wav = np.concatenate([trim_silence(load(r["path"])) for r in ro[spk]["enrol"]])
            emb = e.embed(wav, SR)
            out[spk] = {"vector": emb.vector.astype(float).round(6).tolist(), "split": split, "corpus": ro[spk]["enrol"][0]["corpus"],
                        "clips": [r["clip_id"] for r in ro[spk]["enrol"]], "seconds": round(len(wav) / SR, 2),
                        "speech_seconds": round(emb.speech_seconds, 2), "model": e.name}
        print(split, sum(1 for v in out.values() if v["split"] == split), "enrolments", flush=True)
    ENROL.write_text(json.dumps(out))
    return ENROL


def embed(name: str) -> Path:
    b, e = Bank6(name), _embedder()
    p = b.dir / "titanet.npy"
    vecs = np.full((len(b), 192), np.nan, np.float32)
    secs = np.zeros(len(b), np.float32)
    for i in range(len(b)):
        r = e.embed(b.wav(i), SR)
        vecs[i], secs[i] = r.vector, r.speech_seconds
        if i % 1000 == 0:
            print(f"  titanet {name}: {i}/{len(b)}", flush=True)
    np.save(p, vecs)
    np.save(b.dir / "speech_seconds.npy", secs)
    return p


def load_enrol() -> tuple[dict, np.ndarray, str]:
    raw = ENROL.read_bytes()
    en = json.loads(raw)
    coh = np.stack([np.array(v["vector"], np.float32) for k, v in sorted(en.items()) if v["split"] == "train"])
    coh /= np.linalg.norm(coh, axis=1, keepdims=True) + 1e-9
    return en, coh, hashlib.sha256(raw).hexdigest()


def _u(key: str) -> float:
    return int(hashlib.sha256(f"kinvox-p6-calibab:{key}".encode()).hexdigest()[:12], 16) / 16 ** 12


def half(spk: str) -> str:
    return "calib-a" if _u(spk) < 0.5 else "calib-b"


def trials(b: Bank6, en: dict, nontarget_per_row: int = 6, seed: int = 0) -> dict:
    """Target bona fide, non-target bona fide (same corpus and other corpora), target spoof rows."""
    rng = np.random.default_rng(seed)
    enrolled = sorted(s for s, v in en.items() if v["split"] == "calib")
    by_corpus = collections.defaultdict(list)
    for s in enrolled:
        by_corpus[en[s]["corpus"]].append(s)
    enrol_clips = {c for s in enrolled for c in en[s]["clips"]}
    R, C, K = [], [], []
    for i, r in enumerate(b.index):
        spk = r.get("speaker")
        if r["clip_id"] in enrol_clips:
            continue
        if r["label"] == "bonafide" and spk in en and en[spk]["split"] == "calib":
            R.append(i); C.append(spk); K.append("target")
            same = [s for s in by_corpus[en[spk]["corpus"]] if s != spk]
            other = [s for s in enrolled if s != spk]
            pick = list(rng.choice(same, min(len(same), nontarget_per_row // 2), replace=False)) if same else []
            pick += list(rng.choice(other, nontarget_per_row - len(pick), replace=False))
            for s in pick:
                R.append(i); C.append(str(s)); K.append("nontarget")
        elif r["label"] == "spoof" and spk in en and en[spk]["split"] == "calib" and r.get("validated_target_impersonation"):
            R.append(i); C.append(spk); K.append("target_spoof")
    return {"row": np.array(R), "claimed": C, "kind": np.array(K)}


def scores(b: Bank6, t: dict, en: dict, coh: np.ndarray) -> dict:
    X = np.load(b.dir / "titanet.npy")[t["row"]]
    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    E = np.stack([np.array(en[s]["vector"], np.float32) for s in t["claimed"]])
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    raw = (X * E).sum(1)
    ce = np.sort(E @ coh.T, axis=1)[:, -20:]
    z = (raw - ce.mean(1)) / (ce.std(1) + 1e-6)
    return {"raw": raw, "znorm": z, "asnorm": asnorm(raw, X, E, coh), "X": X, "E": E}


def _thr_far(neg: np.ndarray, far: float) -> float:
    neg = np.sort(neg)
    return float(np.quantile(neg, 1 - far, method="higher")) if len(neg) else float("inf")


def _q_features(s: np.ndarray, secs: np.ndarray, groups: list[str]) -> np.ndarray:
    oh = np.array([[g == x for x in GROUPS] for g in groups], float)
    return np.column_stack([s, np.minimum(secs, 4.0), oh, oh * s[:, None]])


def study() -> Path:
    from sklearn.linear_model import LogisticRegression

    en, coh, en_hash = load_enrol()
    b = Bank6("calib")
    t = trials(b, en)
    sc = scores(b, t, en, coh)
    secs = np.load(b.dir / "speech_seconds.npy")[t["row"]]
    rows = [b.index[i] for i in t["row"]]
    group = [r["group"] for r in rows]
    spk_true = [r.get("speaker") for r in rows]
    halfs = np.array([half(c) for c in t["claimed"]])
    kind = t["kind"]
    res = {"enrolment_sha256": en_hash, "cohort_speakers": int(len(coh)), "bank_index_sha256": b.meta["index_sha256"],
           "trials": {k: int((kind == k).sum()) for k in ("target", "nontarget", "target_spoof")},
           "calib_speakers": len({c for c in t["claimed"]}), "methods": {}}
    for fit_h, test_h in (("calib-a", "calib-b"), ("calib-b", "calib-a")):
        fit, test = halfs == fit_h, halfs == test_h
        clean = np.array([g == "clean" for g in group])
        for method in ("raw", "znorm", "asnorm", "asnorm_chan", "qlogistic"):
            if method == "qlogistic":
                F = _q_features(sc["asnorm"], secs, group)
                m = (fit & (kind != "target_spoof"))
                lr = LogisticRegression(max_iter=2000, C=1.0).fit(F[m], (kind[m] == "target").astype(int))
                s = lr.decision_function(F)
            else:
                s = sc["asnorm" if method == "asnorm_chan" else method]
            for prof, far in FAR_TARGETS.items():
                key = f"{method}|{prof}|fit={fit_h}"
                if method == "asnorm_chan":
                    thr = {g: _thr_far(s[fit & (kind == "nontarget") & (np.array(group) == g)], far) for g in GROUPS}
                    acc = np.array([s[i] >= thr[group[i]] for i in range(len(s))])
                else:
                    thr = _thr_far(s[fit & clean & (kind == "nontarget")], far)
                    acc = s >= thr
                out = {"threshold": thr}
                for g in ("all",) + GROUPS:
                    gm = test & (np.ones(len(s), bool) if g == "all" else np.array([x == g for x in group]))
                    tm, nm, sm = gm & (kind == "target"), gm & (kind == "nontarget"), gm & (kind == "target_spoof")
                    out[g] = {"FRR": rate(int((~acc[tm]).sum()), int(tm.sum())), "FAR": rate(int(acc[nm].sum()), int(nm.sum())),
                              "clone_acceptance_speaker_only": rate(int(acc[sm].sum()), int(sm.sum()))}
                tm = test & (kind == "target")
                corp = collections.defaultdict(lambda: [0, 0, 0, 0])
                for i in np.where(test & (kind != "target_spoof"))[0]:
                    c = en[t["claimed"][i]]["corpus"]
                    if kind[i] == "target":
                        corp[c][0] += int(not acc[i]); corp[c][1] += 1
                    else:
                        corp[c][2] += int(acc[i]); corp[c][3] += 1
                out["by_corpus"] = {c: {"FRR": rate(v[0], v[1]), "FAR": rate(v[2], v[3])} for c, v in sorted(corp.items())}
                rej = collections.defaultdict(list)
                for i in np.where(tm)[0]:
                    rej[t["claimed"][i]].append(not acc[i])
                per = {s: float(np.mean(v)) for s, v in rej.items() if len(v) >= 4}
                out["per_speaker_FRR"] = {"speakers": len(per), "worst": max(per.items(), key=lambda kv: kv[1]) if per else None,
                                          "speakers_over_20pct": sum(v > 0.2 for v in per.values()),
                                          "bootstrap": speaker_compromise(~acc[tm], [t["claimed"][i] for i in np.where(tm)[0]])}
                nm = test & (kind == "nontarget")
                out["per_speaker_FAR"] = speaker_compromise(acc[nm], [t["claimed"][i] for i in np.where(nm)[0]])
                res["methods"][key] = out
    DOCS.mkdir(parents=True, exist_ok=True)
    p = DOCS / "speaker_calibration.json"
    p.write_text(json.dumps(res, indent=1, default=float))
    summary = {}
    for k, v in res["methods"].items():
        summary[k] = {"FAR_clean": round(v["clean"]["FAR"]["rate"], 4), "FAR_all": round(v["all"]["FAR"]["rate"], 4),
                      "FRR_clean": round(v["clean"]["FRR"]["rate"], 4), "FRR_tel": round(v["telephone"]["FRR"]["rate"], 4),
                      "FRR_all": round(v["all"]["FRR"]["rate"], 4), "worst_corpus_FAR": max((c["FAR"]["rate"] for c in v["by_corpus"].values()), default=None)}
    (DOCS / "speaker_calibration_summary.json").write_text(json.dumps(summary, indent=1, default=float))
    return p


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "enrol":
        print(enrol())
    elif cmd == "embed":
        for n in sys.argv[2:]:
            print(embed(n))
    elif cmd == "study":
        print(study())
