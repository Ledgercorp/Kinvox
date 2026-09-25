"""Phase 5 development report (never the final set).

    python -m kinvox_ml.evaluation.dev_report --bank calib --train-bank train \
        --run lcnn=<run_dir> --run rawresnet=<run_dir> --run sslhead=<run_dir> --out <json>

Protocol
    thresholds and fusion are fitted on calib-b; every number reported is measured on calib-a.
    SASV learners are fitted on TRAIN train-val trials (speaker-disjoint from the detectors'
    training data) and scored on calib-a.
    CM operating point: 5 % bona fide rejection on calib-b (all conditions pooled).
    Speaker operating point: 0.5 % impostor acceptance on calib-b clean trials.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

from ..augment import CONDITION_GROUPS
from ..data import Bank
from ..fusion.fuse import fit as fit_fusion
from ..sasv import prototype as sv
from .metrics import correlation, eer, rate, speaker_compromise, threshold_at_bpcer

BPCER = 0.05
SPK_FAR = 0.005


def clip_level(bank: Bank, window_scores: dict[str, np.ndarray]) -> tuple[list[dict], dict[str, np.ndarray], list[list[int]]]:
    """Average window scores per (clip, condition). Returns clip records, clip scores, row groups."""
    groups: dict[tuple, list[int]] = defaultdict(list)
    for i, r in enumerate(bank.index):
        groups[(r["clip_id"], r.get("condition", "clean"))].append(i)
    keys = sorted(groups)
    recs, rows = [], []
    for k in keys:
        r0 = bank.index[groups[k][0]]
        recs.append({f: r0.get(f) for f in ("clip_id", "path", "label", "speaker", "voice", "generator", "architecture_family",
                                             "vocoder_family", "kind", "sub_split", "condition")})
        rows.append(groups[k])
    scores = {n: np.array([float(np.mean(s[g])) for g in rows]) for n, s in window_scores.items()}
    return recs, scores, rows


def group_of(cond: str) -> str:
    for g, cs in CONDITION_GROUPS.items():
        if cond in cs:
            return g
    return cond


def detector_block(name: str, s: np.ndarray, recs: list[dict], a: np.ndarray, b: np.ndarray) -> dict:
    y = np.array([r["label"] == "spoof" for r in recs])
    thr = threshold_at_bpcer(s[b & ~y], BPCER)
    out = {"threshold_calib_b": thr, "eer_calib_a": eer(s[a & ~y], s[a & y])[0], "by_family": {}, "by_condition_group": {}}
    fams = sorted({r["architecture_family"] for r in recs if r["label"] == "spoof"})
    for f in fams:
        m = a & np.array([r["architecture_family"] == f for r in recs])
        acc = int((s[m] < thr).sum())
        out["by_family"][f] = {"eer_vs_all_bonafide": eer(s[a & ~y], s[m])[0], "spoof_accepted_at_op": rate(acc, int(m.sum()))}
    for g in CONDITION_GROUPS:
        m = a & np.array([group_of(r["condition"]) == g for r in recs])
        if m.sum() == 0:
            continue
        out["by_condition_group"][g] = {
            "eer": eer(s[m & ~y], s[m & y])[0],
            "bonafide_rejected": rate(int((s[m & ~y] >= thr).sum()), int((m & ~y).sum())),
            "spoof_accepted": rate(int((s[m & y] < thr).sum()), int((m & y).sum())),
        }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", default="calib")
    ap.add_argument("--train-bank", default="train")
    ap.add_argument("--run", action="append", default=[], help="name=run_dir")
    ap.add_argument("--baselines", default="aasist,aasist-l")
    ap.add_argument("--fusion", action="append", default=[], help="name=det1,det2 (added to the default sets)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    b = Bank(args.bank)
    win = {}
    runs = dict(r.split("=", 1) for r in args.run)
    for n, d in runs.items():
        win[n] = np.load(Path(d) / f"scores_{args.bank}.npy")
    for n in [x for x in args.baselines.split(",") if x]:
        p = b.dir / f"{n}.npy"
        if p.exists():
            win[n] = np.load(p)
    recs, S, rows = clip_level(b, win)
    a = np.array([r["sub_split"] == "calib-a" for r in recs])
    bb = np.array([r["sub_split"] == "calib-b" for r in recs])
    y = np.array([r["label"] == "spoof" for r in recs])
    report: dict = {"bank": args.bank, "bank_index_sha256": b.meta["index_sha256"], "runs": runs,
                    "counts": {"calib_a_clips": int(a.sum()), "calib_b_clips": int(bb.sum()), "spoof_a": int((a & y).sum()), "bona_a": int((a & ~y).sum())},
                    "detectors": {}, "correlation": {}, "fusion": {}}
    for n, s in S.items():
        report["detectors"][n] = detector_block(n, s, recs, a, bb)
        print(n, "EER calib-a", round(report["detectors"][n]["eer_calib_a"], 4), flush=True)

    # ---- correlation of errors (calib-a, thresholds from calib-b)
    names = sorted(S)
    for n1, n2 in combinations(names, 2):
        t1, t2 = report["detectors"][n1]["threshold_calib_b"], report["detectors"][n2]["threshold_calib_b"]
        report["correlation"][f"{n1}|{n2}"] = correlation(S[n1][a], S[n2][a], y[a].astype(int), t1, t2)

    # ---- fusion: fitted on calib-b, reported on calib-a
    fusion_sets = {"kinvox_cm": [n for n in names if n in runs], "kinvox_cm+aasist": [n for n in names]}
    for spec in args.fusion:
        k, v = spec.split("=", 1)
        fusion_sets[k] = [x for x in v.split(",") if x in S]
    fused_scores = {}
    seen_members = set()
    for fname, members in fusion_sets.items():
        if not members or tuple(members) in seen_members:
            continue  # empty, or identical to a set already fitted
        seen_members.add(tuple(members))
        X = np.stack([S[n] for n in members], 1)
        f = fit_fusion(members, X[bb], y[bb].astype(int), fitted_on={"bank": args.bank, "sub_split": "calib-b", "clips": int(bb.sum())})
        z = np.array([f.logit(dict(zip(members, row))) for row in X])
        fused_scores[fname] = z
        blk = detector_block(fname, z, recs, a, bb)
        blk["weights"] = dict(zip(members, [round(w, 4) for w in f.weights]))
        blk["missing_offsets"] = dict(zip(members, [round(w, 4) for w in f.missing_offsets]))
        blk["fusion_json"] = json.loads(f.to_json())
        report["fusion"][fname] = blk
        print(fname, "EER calib-a", round(blk["eer_calib_a"], 4), "weights", blk["weights"], flush=True)

    # ---- complete policy and SASV (needs speaker embeddings on both banks)
    if (b.dir / "titanet.npy").exists():
        report["policy"] = policy_and_sasv(b, Bank(args.train_bank), recs, rows, S, fused_scores, report, runs)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1, default=float))
    print("wrote", args.out)


def _enroll(bank: Bank, key: str) -> dict[str, np.ndarray]:
    return {s: np.array(v["vector"], np.float32) for s, v in json.loads((bank.dir / f"enroll_{key}.json").read_text()).items()}


def policy_and_sasv(b: Bank, tb: Bank, recs, rows, S, fused, report, runs) -> dict:
    out: dict = {}
    enroll_files = json.loads((b.dir / "enroll_files.json").read_text())
    embs = {k: np.load(b.dir / f"{k}.npy") for k in ("titanet", "resemblyzer")}
    enr = {k: _enroll(b, k) for k in embs}
    enrolled = set(enr["titanet"])
    cohort = None
    if (tb.dir / "enroll_titanet.json").exists():
        from ..speaker.norm import load_cohort

        cohort, cohort_sha = load_cohort(tb.dir / "enroll_titanet.json")
        out["cohort"] = {"path": str((tb.dir / "enroll_titanet.json").relative_to(tb.dir.parent.parent)), "sha256": cohort_sha, "speakers": int(len(cohort))}
    # clip-level rows -> use the first window of each clip-condition as the trial row
    first = np.array([g[0] for g in rows])
    clip_of_row = {int(r): i for i, r in enumerate(first)}
    for sub in ("calib-a", "calib-b"):
        sel = first[[i for i, r in enumerate(recs) if r["sub_split"] == sub]]
        # every other enrolled speaker: the 0.5 % impostor threshold needs thousands of pairs, not hundreds
        t = sv.build_trials(b.index, enrolled, sel, enroll_files, nontarget_per_row=len(enrolled))
        ci = np.array([clip_of_row[int(r)] for r in t.row])
        cos = {k: sv.cosine_scores(embs[k], enr[k], t) for k in embs}
        if cohort is not None:  # AS-norm challenger on TitaNet, cohort = TRAIN speakers
            from ..speaker.norm import asnorm

            cos["titanet_asnorm"] = asnorm(cos["titanet"], embs["titanet"][t.row], np.stack([enr["titanet"][c] for c in t.claimed]), cohort)
        out[sub] = {"trials": t, "clip": ci, "cos": cos}
    res: dict = {"speaker_models": {}, "cascade": {}}
    kinds = lambda t: np.array(t.kind)
    cond = lambda ci: np.array([recs[i]["condition"] for i in ci])
    fused_name = "kinvox_cm" if "kinvox_cm" in fused else None
    for spk_model in ("titanet", "titanet_asnorm", "resemblyzer"):
        if spk_model not in out["calib-a"]["cos"]:
            continue
        tb_ = out["calib-b"]
        kb, cb = kinds(tb_["trials"]), cond(tb_["clip"])
        imp = tb_["cos"][spk_model][(kb == sv.NT_BONA) & (cb == "clean")]
        tau = float(np.quantile(imp, 1 - SPK_FAR, method="higher")) if len(imp) else float("nan")
        ta = out["calib-a"]
        ka, ca = kinds(ta["trials"]), cond(ta["clip"])
        c = ta["cos"][spk_model]
        blk = {"tau_spk_calib_b": tau, "impostor_pairs_calib_b": int(len(imp)), "genuine_by_group": {}, "impostor_clean": None,
               "target_clone_passes_speaker_only": {}}
        for g, cs in CONDITION_GROUPS.items():
            m = (ka == sv.POS) & np.isin(ca, cs)
            if m.sum():
                blk["genuine_by_group"][g] = rate(int((c[m] >= tau).sum()), int(m.sum()))
        m = (ka == sv.NT_BONA) & (ca == "clean")
        blk["impostor_clean"] = rate(int((c[m] >= tau).sum()), int(m.sum()))
        m = ka == sv.T_SPOOF
        gens = np.array([recs[i]["generator"] for i in ta["clip"]])
        for gname in sorted(set(gens[m])):
            mm = m & (gens == gname)
            blk["target_clone_passes_speaker_only"][gname] = rate(int((c[mm] >= tau).sum()), int(mm.sum()))
        eer_ = eer(-c[(ka == sv.POS) & (ca == "clean")], -c[(ka == sv.NT_BONA) & (ca == "clean")])[0]
        blk["eer_clean_calib_a"] = eer_
        res["speaker_models"][spk_model] = blk
        # ---- cascade with the fused CM
        cm_list = list(fused) if spk_model.startswith("titanet") else ([fused_name] if fused_name else [])
        for cm_name in cm_list + [n for n in S if n.startswith("aasist")][:1]:
            z = fused[cm_name] if cm_name in fused else S[cm_name]
            tau_cm = report["fusion"][cm_name]["threshold_calib_b"] if cm_name in fused else report["detectors"][cm_name]["threshold_calib_b"]
            zc = z[ta["clip"]]
            accept = (c >= tau) & (zc < tau_cm)
            blk2 = {"tau_cm": tau_cm, "genuine_by_group": {}, "impostor_clean": None, "target_clones": {}}
            for g, cs in CONDITION_GROUPS.items():
                mm = (ka == sv.POS) & np.isin(ca, cs)
                if mm.sum():
                    blk2["genuine_by_group"][g] = rate(int(accept[mm].sum()), int(mm.sum()))
            mm = (ka == sv.NT_BONA) & (ca == "clean")
            blk2["impostor_clean"] = rate(int(accept[mm].sum()), int(mm.sum()))
            for gname in sorted(set(gens[ka == sv.T_SPOOF])):
                mm = (ka == sv.T_SPOOF) & (gens == gname)
                spk = [ta["trials"].claimed[i] for i in np.where(mm)[0]]
                blk2["target_clones"][gname] = speaker_compromise(accept[mm], spk)
            for g, cs in CONDITION_GROUPS.items():
                mm = (ka == sv.T_SPOOF) & np.isin(ca, cs)
                if mm.sum():
                    blk2.setdefault("target_clones_by_group", {})[g] = rate(int(accept[mm].sum()), int(mm.sum()))
            res["cascade"][f"{spk_model}+{cm_name}"] = blk2
    res["cohort"] = out.get("cohort")
    res["sasv"] = sasv_compare(b, tb, recs, rows, S, fused, out, runs, report)
    return res


def sasv_compare(b, tb, recs, rows, S, fused, out, runs, report) -> dict:
    """Cascade vs score-level SASV vs embedding-level SASV on calib-a trials.
    Learned systems are fitted on TRAIN train-val trials, where no detector was trained."""
    cm_names = [n for n in S if n in runs]
    if not cm_names or not (tb.dir / "titanet.npy").exists():
        return {"skipped": "needs Kinvox-CM runs and train-bank speaker embeddings"}
    # ---- train-val trials (window level)
    val_idx = np.load(Path(runs[cm_names[0]]) / "idx_train-val.npy")
    cm_val = {n: dict(zip(np.load(Path(runs[n]) / "idx_train-val.npy").tolist(), np.load(Path(runs[n]) / "scores_train-val.npy").tolist())) for n in cm_names}
    t_emb = np.load(tb.dir / "titanet.npy")
    t_enr = _enroll(tb, "titanet")
    t_tr = sv.build_trials(tb.index, set(t_enr), val_idx, json.loads((tb.dir / "enroll_files.json").read_text()), nontarget_per_row=2, seed=1)
    ytr = np.array([k == sv.POS for k in t_tr.kind], dtype=int)
    cos_tr = sv.cosine_scores(t_emb, t_enr, t_tr)
    Xtr = np.column_stack([cos_tr] + [np.array([cm_val[n][int(r)] for r in t_tr.row]) for n in cm_names])
    # monotonic: speaker similarity may only raise acceptance, CM spoof logits may only lower it
    lr = sv.fit_monotonic_lr(Xtr, ytr, signs=[1] + [-1] * len(cm_names))
    # ---- calib-a trials (clip level, same as the cascade)
    ta = out["calib-a"]
    ka = np.array(ta["trials"].kind)
    Xa = np.column_stack([ta["cos"]["titanet"]] + [S[n][ta["clip"]] for n in cm_names])
    s_score = lr.decision_function(Xa)
    res = {"score_level": {"features": ["titanet_cos"] + cm_names, "coef": lr.coef_[0].tolist(), "intercept": float(lr.intercept_[0])}}
    # ---- embedding-level (TitaNet pair features + PCA-reduced SSL statistics of the test window)
    if (tb.dir / "ssl.npy").exists() and (b.dir / "ssl.npy").exists():
        from sklearn.decomposition import PCA

        ssl_tr = np.asarray(np.load(tb.dir / "ssl.npy", mmap_mode="r")[t_tr.row], np.float32).mean(1)
        pca = PCA(64, random_state=0).fit(ssl_tr)
        E_enr_tr = np.stack([t_enr[c] for c in t_tr.claimed])
        m = sv.fit_embedding_sasv(t_emb[t_tr.row], E_enr_tr, pca.transform(ssl_tr), ytr)
        import torch

        first = np.array([rows[i][0] for i in ta["clip"]])
        ssl_a = np.asarray(np.load(b.dir / "ssl.npy", mmap_mode="r")[first], np.float32).mean(1)
        enr_a = _enroll(b, "titanet")
        with torch.inference_mode():
            s_emb = m(torch.from_numpy(np.load(b.dir / "titanet.npy")[first]), torch.from_numpy(np.stack([enr_a[c] for c in ta["trials"].claimed])),
                      torch.from_numpy(pca.transform(ssl_a).astype(np.float32))).numpy()
    else:
        s_emb = None
    # ---- compare at a common operating point: 90 % acceptance of clean target bona fide
    cond = np.array([recs[i]["condition"] for i in ta["clip"]])
    gens = np.array([recs[i]["generator"] for i in ta["clip"]])
    pos_clean = (ka == sv.POS) & (cond == "clean")

    def at_op(score_accept):  # higher = more likely accepted
        thr = np.quantile(score_accept[pos_clean], 0.10)
        acc = score_accept >= thr
        o = {"threshold": float(thr), "genuine_clean": rate(int(acc[pos_clean].sum()), int(pos_clean.sum())),
             "impostor_clean": rate(int(acc[(ka == sv.NT_BONA) & (cond == "clean")].sum()), int(((ka == sv.NT_BONA) & (cond == "clean")).sum())),
             "target_spoof_by_generator": {}}
        for g in sorted(set(gens[ka == sv.T_SPOOF])):
            mm = (ka == sv.T_SPOOF) & (gens == g)
            o["target_spoof_by_generator"][g] = rate(int(acc[mm].sum()), int(mm.sum()))
        return o

    fz = fused.get("kinvox_cm")
    systems = {"score_level": s_score, "speaker_only_titanet": np.asarray(ta["cos"]["titanet"], float)}
    if s_emb is not None:
        systems["embedding_level"] = s_emb
    if fz is not None:  # the cascade expressed as one score: min of the two margins
        tau_spk = report["policy_speaker_tau"] if "policy_speaker_tau" in report else None
        c = ta["cos"]["titanet"]
        z = fz[ta["clip"]]
        systems["cascade_minmargin"] = np.minimum((c - np.median(c[pos_clean])) / (np.std(c[pos_clean]) + 1e-6), -(z - np.median(z[pos_clean])) / (np.std(z[pos_clean]) + 1e-6))
    for name, sc in systems.items():
        res[name] = {**res.get(name, {}), **at_op(np.asarray(sc, float))}
    return res


if __name__ == "__main__":
    main()
