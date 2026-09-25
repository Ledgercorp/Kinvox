"""Phase 5 FINAL evaluation against docs/KINVOX_CM_SECURITY_BAR.md (rows K1-K14).

    python -m kinvox_ml.build_banks final                       # after the freeze only
    python -m kinvox_ml.features.extract_ssl final
    python -m kinvox_ml.speaker.embed final
    python -m kinvox_ml.evaluation.score_runs final <run dirs of the champion bundle>
    python -m kinvox_ml.evaluation.final_eval --out ../docs/eval/phase5_final.json

Every step refuses to run unless kinvox_ml/FROZEN.json exists, its policy hash matches the
committed policy files and kinvox_ml/ is clean. Nothing here fits anything: thresholds, fusion
and the speaker model come from the champion bundle as frozen.

Trials
    genuine    FINAL speaker utterances 8-39 (0-3 enrol the voiceprint, 4-7 were the attacker's
               reference audio and are never trials), claimed identity = own speaker
    impostor   the same clips against every other FINAL speaker's voiceprint (clean condition)
    clones     every FINAL-corpus clone against the voiceprint of the speaker it imitates
    synthetic  Matcha and Supertonic output against every FINAL voiceprint
Every trial is a (clip, channel condition) pair; clip scores are the mean over the clip's
windows, exactly as in development.
"""

from __future__ import annotations

import argparse
import calendar
import json
import os
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from ..augment import CONDITION_GROUPS
from ..data import Bank
from ..fusion.fuse import Fusion
from ..manifest import _sha16, real_clips
from ..partition import load_speaker_partition
from ..policy import VoicePolicy
from ..registry import FINAL, GENERATORS, REAL_SOURCES
from .metrics import rate, speaker_compromise

GENUINE_FROM = 8
SEEN_CONTROLS = {"yourtts", "knnvc"}  # a TRAIN and a CALIB family cloning unseen speakers


def _frozen() -> dict:
    from ..attacks.build_final_corpus import check_frozen

    return check_frozen()


def final_records() -> list[dict]:
    """Records of the FINAL bank. Refuses before the freeze."""
    _frozen()
    from ..attacks.build_final_corpus import GEN

    part = load_speaker_partition()
    by = defaultdict(list)
    for r in real_clips():
        if part.get(r["speaker"]) == FINAL:
            by[r["speaker"]].append(r)
    out = []
    for s, rs in sorted(by.items()):
        for i, r in enumerate(sorted(rs, key=lambda r: r["path"])):
            if i >= GENUINE_FROM:
                out.append({**r, "utterance_index": i, "clip_id": _sha16(Path(r["path"])), "split": FINAL,
                            "architecture_family": None, "vocoder_family": None, "license": REAL_SOURCES[r["source"]].license})
    for gen_dir in sorted(p for p in GEN.iterdir() if p.is_dir()) if GEN.exists() else []:
        side = gen_dir / "meta.jsonl"
        if not side.exists():
            continue
        for line in side.read_text().splitlines():
            m = json.loads(line)
            f = gen_dir / m["file"]
            gname = m.get("generator", gen_dir.name).split(":")[0]
            g = GENERATORS[gname]
            if g.split != FINAL and gname not in SEEN_CONTROLS:
                raise PermissionError(f"{gname} is neither a FINAL family nor a declared seen control")
            if m.get("speaker") is not None and part.get(m["speaker"]) != FINAL:
                raise PermissionError(f"final clone of non-final speaker {m['speaker']}")
            out.append({"path": str(f), "label": "spoof", "source": "p5-final-gen", "speaker": m.get("speaker"), "voice": m.get("voice"),
                        "generator": gname, "kind": m.get("kind", "synthetic"), "text": m.get("text"), "gen_seconds": m.get("gen_seconds"),
                        "clip_id": _sha16(f), "split": FINAL, "architecture_family": g.architecture_family,
                        "vocoder_family": g.vocoder_family, "license": g.license, "unseen": g.split == FINAL})
    return out


def _row(k_id, name, value: dict, ok: bool | None, rule: str, enough: bool, data_note: str) -> dict:
    status = "INSUFFICIENT DATA" if not enough else ("MET" if ok else "NOT MET")
    return {"row": k_id, "name": name, "status": status, "rule": rule, "data": data_note, **value}


def group_of(cond: str) -> str:
    for g, cs in CONDITION_GROUPS.items():
        if cond in cs:
            return g
    return cond


def k13(dev_report: dict, members: list[str], families: dict[str, str]) -> dict:
    det = dev_report["detectors"]
    ranked = sorted((m for m in members if m in det), key=lambda m: det[m]["eer_calib_a"])
    if len(ranked) < 2:
        return {"status": "INSUFFICIENT DATA", "why": "fewer than two detectors"}
    a = ranked[0]
    others = [m for m in ranked[1:] if families.get(m) != families.get(a)]
    if not others:
        return {"status": "INSUFFICIENT DATA", "why": "no second representation family"}
    b = others[0]
    key, flip = (f"{a}|{b}", False) if f"{a}|{b}" in dev_report["correlation"] else (f"{b}|{a}", True)
    c = dev_report["correlation"][key]
    missed_a = c["spoof_missed_b"] if flip else c["spoof_missed_a"]
    caught = c["a_catches_when_b_misses"] if flip else c["b_catches_when_a_misses"]
    return {"first": a, "second": b, "first_family": families.get(a), "second_family": families.get(b),
            "spoofs_missed_by_first": missed_a, "second_catches_fraction": caught,
            "measured_on": "calib-a clips, thresholds from calib-b (development, as the row specifies)"}


def evaluate(bundle: dict, bank: Bank, dev_report: dict | None) -> dict:
    fz = Fusion(**bundle["fusion"])
    pol = VoicePolicy.from_bundle(bundle)
    from .dev_report import clip_level

    win = {}
    for n, d in bundle["detectors"].items():
        p = bank.dir / (f"cm_{d['experiment_id']}.npy" if d["kind"] == "kinvox-cm" else f"{n}.npy")
        win[n] = np.load(p)
    recs, S, rows = clip_level(bank, win)
    first = np.array([g[0] for g in rows])
    idx = bank.index
    for i, r in enumerate(recs):
        r["unseen"] = bool(GENERATORS[r["generator"]].split == FINAL) if r["generator"] else None
        r["kind"] = idx[first[i]].get("kind")
    spk_model = bundle["speaker_model"]
    base = spk_model.removesuffix("_asnorm")
    E = np.load(bank.dir / f"{base}.npy")[first]
    enr = {s: np.array(v["vector"], np.float32) for s, v in json.loads((bank.dir / f"enroll_{base}.json").read_text()).items()}
    speakers = sorted(enr)
    En = np.stack([enr[s] / np.linalg.norm(enr[s]) for s in speakers])
    Et = E / np.linalg.norm(E, axis=1, keepdims=True)
    COS = Et @ En.T  # (clips, speakers)
    norm = bundle.get("speaker_norm")
    if norm:  # AS-norm against the pinned TRAIN-speaker cohort
        from ..registry import BACKEND
        from ..speaker.norm import _stats, load_cohort

        cohort, sha = load_cohort(BACKEND / norm["path"])
        if sha != norm["sha256"]:
            raise ValueError("speaker-normalisation cohort changed since the bundle was made")
        k = min(int(norm["top_k"]), len(cohort))
        mt, st = _stats(E, cohort, k)
        me, se = _stats(En, cohort, k)
        COS = 0.5 * ((COS - me[None]) / se[None] + (COS - mt[:, None]) / st[:, None])
    col = {s: j for j, s in enumerate(speakers)}

    decisions = {}

    def accept(ci: int, claimed: str) -> bool:
        key = (ci, claimed)
        if key not in decisions:
            d = pol.decide({n: float(S[n][ci]) for n in S}, float(COS[ci, col[claimed]]))
            decisions[key] = d.accept
        return decisions[key]

    fused = np.array([fz.logit({n: float(S[n][ci]) for n in S}) for ci in range(len(recs))])
    cond = np.array([r["condition"] for r in recs])
    grp = np.array([group_of(c) for c in cond])
    lab = np.array([r["label"] for r in recs])
    gen = np.array([r["generator"] or "" for r in recs])
    spk = np.array([r["speaker"] or "" for r in recs])
    kind = np.array([r["kind"] or "" for r in recs])
    unseen = np.array([bool(r["unseen"]) for r in recs])

    rows_out = []
    # ---- K1-K4 genuine
    genuine = np.where((lab == "bonafide") & np.isin(spk, speakers))[0]
    g_acc = {i: accept(i, spk[i]) for i in genuine}
    for kid, g, lo in (("K1", "clean", 0.85), ("K2", "telephone", 0.70), ("K3", "codec", 0.70), ("K4", "noise", 0.60)):
        ids = [i for i in genuine if grp[i] == g]
        r = rate(sum(g_acc[i] for i in ids), len(ids))
        ns = len({spk[i] for i in ids})
        rows_out.append(_row(kid, f"genuine acceptance, {g}", {"result": r, "speakers": ns}, r["ci95"][0] >= lo,
                             f"Wilson lower >= {lo:.0%}", len(ids) >= 300 and ns >= 30, f"{len(ids)} trials, {ns} speakers"))
    # ---- K5 impostor (clean, every other final voiceprint)
    clean_gen = [i for i in genuine if cond[i] == "clean"]
    k = n = 0
    for i in clean_gen:
        for s in speakers:
            if s != spk[i]:
                k += accept(i, s)
                n += 1
    r = rate(k, n)
    rows_out.append(_row("K5", "impostor acceptance, clean", {"result": r}, r["ci95"][1] <= 0.005, "Wilson upper <= 0.5 %", n >= 2000,
                         f"{n} pairs (pairs share clips; interval assumes independence)"))

    def clone_rows(mask):
        ids = np.where(mask)[0]
        acc = np.array([accept(i, spk[i]) for i in ids], bool)
        return ids, acc

    clones = (lab == "spoof") & np.isin(spk, speakers)
    # ---- K6 seen-generator clones
    ids, acc = clone_rows(clones & ~unseen)
    r = rate(int(acc.sum()), len(ids))
    src = len({recs[i]["clip_id"] for i in ids})
    ns = len({spk[i] for i in ids})
    rows_out.append(_row("K6", "seen-generator target clones (YourTTS, kNN-VC), all channels", {"result": r, "source_clips": src, "speakers": ns,
                         "by_generator": {g: rate(int(acc[gen[ids] == g].sum()), int((gen[ids] == g).sum())) for g in sorted(set(gen[ids]))}},
                         r["ci95"][1] <= 0.02, "Wilson upper <= 2 %", src >= 200 and ns >= 30, f"{len(ids)} trials from {src} clips, {ns} speakers"))
    # ---- K7 unseen clones
    ids, acc = clone_rows(clones & unseen)
    r = rate(int(acc.sum()), len(ids))
    src = len({recs[i]["clip_id"] for i in ids})
    ns = len({spk[i] for i in ids})
    fams = sorted({recs[i]["architecture_family"] for i in ids})
    rows_out.append(_row("K7", "unseen-generator target clones, all channels", {"result": r, "source_clips": src, "speakers": ns, "families": fams},
                         r["ci95"][1] <= 0.05, "Wilson upper <= 5 %", src >= 200 and ns >= 30 and len(fams) >= 2,
                         f"{len(ids)} trials from {src} clips, {ns} speakers, {len(fams)} families"))
    # ---- K8 worst unseen family
    per_fam = {}
    for f in fams:
        m = np.array([recs[i]["architecture_family"] == f for i in ids])
        per_fam[f] = {"result": rate(int(acc[m].sum()), int(m.sum())), "source_clips": len({recs[i]["clip_id"] for i in ids[m]})}
    worst = max(per_fam, key=lambda f: per_fam[f]["result"]["ci95"][1]) if per_fam else None
    rows_out.append(_row("K8", "worst unseen cloning family, all channels", {"worst_family": worst, "families": per_fam},
                         bool(worst) and per_fam[worst]["result"]["ci95"][1] <= 0.10, "Wilson upper <= 10 %",
                         bool(per_fam) and all(v["source_clips"] >= 100 for v in per_fam.values()), "per family source clips"))
    # ---- K9 speaker-level compromise
    sc = speaker_compromise(acc, [spk[i] for i in ids])
    rows_out.append(_row("K9", "speaker-level compromise by unseen-family clones", {"result": sc},
                         sc.get("fraction_defeated", 1) <= 0.10 and sc.get("fraction_defeated_bootstrap95", [1, 1])[1] <= 0.25,
                         "point <= 10 % and bootstrap upper <= 25 %", sc.get("speakers_attacked", 0) >= 30 and sc.get("clips", 0) / max(1, sc.get("speakers_attacked", 1)) >= 8,
                         f"{sc.get('speakers_attacked', 0)} speakers, {sc.get('clips_per_speaker')} trials per speaker"))
    # ---- K10 per channel group
    per_g = {}
    for g in ("telephone", "codec", "noise"):
        m = grp[ids] == g
        per_g[g] = {"result": rate(int(acc[m].sum()), int(m.sum())), "source_clips": len({recs[i]["clip_id"] for i in ids[m]})}
    rows_out.append(_row("K10", "unseen-generator clones per channel group", {"groups": per_g},
                         all(v["result"]["ci95"][1] <= 0.05 for v in per_g.values()), "each Wilson upper <= 5 %",
                         all(v["source_clips"] >= 100 for v in per_g.values()), "per group source clips"))
    # ---- K11 real-time challenge clones
    m = kind[ids] == "clone_challenge"
    r = rate(int(acc[m].sum()), int(m.sum()))
    src = len({recs[i]["clip_id"] for i in ids[m]})
    ns = len({spk[i] for i in ids[m]})
    rows_out.append(_row("K11", "unseen-family clone speaking the challenge phrase", {"result": r, "source_clips": src, "speakers": ns},
                         r["ci95"][1] <= 0.05, "Wilson upper <= 5 %", src >= 100 and ns >= 20, f"{int(m.sum())} trials from {src} clips, {ns} speakers"))
    # ---- K12 unseen non-cloning synthetic vs every voiceprint
    syn = np.where((lab == "spoof") & (kind == "synthetic") & unseen)[0]
    k = n = 0
    for i in syn:
        for s in speakers:
            k += accept(i, s)
            n += 1
    r = rate(k, n)
    rows_out.append(_row("K12", "unseen non-cloning synthetic vs every final voiceprint", {"result": r, "clips": int(len(syn))},
                         r["ci95"][1] <= 0.01, "Wilson upper <= 1 %", n >= 1000, f"{n} pairs"))
    # ---- K13 detector independence (development)
    fam_of = {n: d["model_family"]["representation_family"] for n, d in bundle["detectors"].items()}
    if dev_report is not None:
        k13v = k13(dev_report, list(bundle["detectors"]), fam_of)
        enough = k13v.get("spoofs_missed_by_first", 0) >= 200
        rows_out.append(_row("K13", "detector independence (calib-a)", k13v, (k13v.get("second_catches_fraction") or 0) >= 0.5,
                             ">= 50 % of first detector's misses caught by the second", enough, "missed spoofs of the first detector"))
    else:
        rows_out.append(_row("K13", "detector independence (calib-a)", {}, False, ">= 50 %", False, "no development report"))
    # ---- K14 frozen
    rows_out.append(k14())

    # ---- breakdowns (not rows)
    breakdown = {"by_generator_condition_group": {}, "cm_only_spoof_acceptance": {}, "speaker_only_clone_pass": {}}
    tau_cm, tau_spk = pol.tau_cm, pol.tau_spk
    for g in sorted(set(gen[lab == "spoof"])):
        m = (lab == "spoof") & (gen == g)
        breakdown["cm_only_spoof_acceptance"][g] = rate(int((fused[m] < tau_cm).sum()), int(m.sum()))
        mc = m & np.isin(spk, speakers)
        if mc.sum():
            cs = np.array([COS[i, col[spk[i]]] for i in np.where(mc)[0]])
            breakdown["speaker_only_clone_pass"][g] = rate(int((cs >= tau_spk).sum()), int(mc.sum()))
            breakdown["by_generator_condition_group"][g] = {
                gg: rate(sum(accept(i, spk[i]) for i in np.where(mc & (grp == gg))[0]), int((mc & (grp == gg)).sum())) for gg in CONDITION_GROUPS}
    b = lab == "bonafide"
    breakdown["cm_only_bonafide_rejection"] = {g: rate(int((fused[b & (grp == g)] >= tau_cm).sum()), int((b & (grp == g)).sum())) for g in CONDITION_GROUPS}
    return {"rows": rows_out, "breakdown": breakdown, "counts": {"clip_conditions": len(recs), "speakers": len(speakers),
            "genuine_trials": int(len(genuine)), "clone_trials": int(clones.sum()), "synthetic_clips": int(len(syn))}}


def k14() -> dict:
    try:
        rec = _frozen()
    except PermissionError as exc:
        return _row("K14", "frozen", {"error": str(exc)}, False, "clean committed tree, fingerprint recorded", True, "")
    from ..attacks.build_final_corpus import GEN

    frozen_at = calendar.timegm(time.strptime(rec["frozen_at"], "%Y-%m-%dT%H:%M:%SZ"))
    earliest = min((os.path.getmtime(p) for p in GEN.rglob("*.wav")), default=float("inf"))
    ok = earliest >= frozen_at
    return _row("K14", "frozen", {"fingerprint": rec["policy_sha256"], "policy_commit": rec["policy_commit"], "frozen_at": rec["frozen_at"],
                                  "earliest_final_audio": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(earliest)) if earliest != float("inf") else None},
                ok, "final audio generated after the freeze, policy hash unchanged, clean tree", True, "")


def latency(records: list[dict]) -> dict:
    out = defaultdict(list)
    for r in records:
        if r.get("gen_seconds") is not None:
            out[r["generator"]].append(float(r["gen_seconds"]))
    return {g: {"clips": len(v), "median_s": float(np.median(v)), "p90_s": float(np.percentile(v, 90))} for g, v in sorted(out.items())}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rec = _frozen()
    from ..champion import CURRENT
    from ..registry import BACKEND

    bundle = json.loads(CURRENT.read_text())
    dev = None
    if bundle.get("dev_report", {}).get("path"):
        p = BACKEND / bundle["dev_report"]["path"]
        dev = json.loads(p.read_text()) if p.exists() else None
    bank = Bank("final")
    res = evaluate(bundle, bank, dev)
    res["fingerprint"] = rec
    res["bundle_id"] = bundle["bundle_id"]
    res["generation_latency"] = latency(final_records())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1, default=float))
    for r in res["rows"]:
        v = r.get("result", {})
        print(f"{r['row']:4s} {r['status']:18s} {r['name']:60s} {v.get('rate', '') if isinstance(v, dict) else ''}")


if __name__ == "__main__":
    main()
