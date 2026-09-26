"""Phase 6 development evaluation of a countermeasure head (never the final set).

Operating point: tau at 5 % bona fide rejection on calib-b (all conditions pooled), clip level.
Everything reported is calib-a (speaker-disjoint from calib-b), the dev-eval bank (families the
head may never have seen) and the replay bank (VOiCES physical replays and their sources).

Shortcut diagnostics
    corpus probe     5-fold logistic regression predicting the genuine CORPUS from (a) the head
                     embedding and (b) the frozen backbone's layer-averaged statistics; reported as
                     balanced accuracy and advantage over chance (1/K). High = corpus identity is
                     linearly recoverable from what the detector looks at.
    separability     silhouette score (cosine) of the head embedding grouped by label, corpus
                     (bona fide only), speaker (bona fide only), channel group and generator (spoof only).
"""

from __future__ import annotations

import collections
import json

import numpy as np

from ..evaluation.metrics import rate
from .heads import cap_constructed, eer, score
from .registry6 import MAX_CONSTRUCTED_SHARE, construction

BPCER = 0.05


def threshold(bona: np.ndarray, bpcer: float = BPCER) -> float:
    return float(np.quantile(np.asarray(bona, float), 1 - bpcer, method="higher")) if len(bona) else float("inf")


def _rej(s, thr) -> dict:
    return rate(int((s >= thr).sum()), len(s))


def _acc(s, thr) -> dict:
    return rate(int((s < thr).sum()), len(s))


def probe(X: np.ndarray, y: list, seed: int = 0) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    keep = np.isin(y, classes[counts >= 5])
    X, y = X[keep], y[keep]
    k = len(np.unique(y))
    if k < 2:
        return {"classes": int(k)}
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5, class_weight="balanced"))
    pred = cross_val_predict(clf, X, y, cv=StratifiedKFold(5, shuffle=True, random_state=seed))
    ba = float(balanced_accuracy_score(y, pred))
    return {"classes": int(k), "n": int(len(y)), "balanced_accuracy": round(ba, 4), "chance": round(1 / k, 4), "advantage": round(ba - 1 / k, 4)}


def silhouettes(E: np.ndarray, groups: dict[str, np.ndarray]) -> dict:
    from sklearn.metrics import silhouette_score

    out = {}
    for name, g in groups.items():
        g = np.asarray(g)
        m = np.array([x is not None and x == x for x in g])
        vals, cnt = np.unique(g[m].astype(str), return_counts=True)
        ok = np.isin(g.astype(str), vals[cnt >= 3]) & m
        if len(np.unique(g[ok].astype(str))) >= 2 and ok.sum() > 10:
            idx = np.where(ok)[0]
            if len(idx) > 3000:
                idx = np.random.default_rng(0).choice(idx, 3000, replace=False)
            out[name] = round(float(silhouette_score(E[idx], g[idx].astype(str), metric="cosine")), 4)
    return out


def corpus_dependence(E_fit: np.ndarray, y_fit: np.ndarray, E_a: np.ndarray, y_a: np.ndarray, corpus_fit: list, corpus_a: list,
                      seed: int = 0, max_rounds: int = 8, stop_advantage: float = 0.05) -> dict:
    """Does spoof separability depend on corpus identity?  Iterative nullspace projection (INLP):
    repeatedly fit a linear corpus probe on bona fide train-val embeddings, project its directions
    out of every embedding, until corpus is no longer recoverable on calib-a bona fide (balanced-
    accuracy advantage < stop_advantage) or max_rounds.  Then refit a logistic spoof classifier on
    the nulled train-val embeddings and compare calib-a EER with the same refit on the intact ones.
    A single LDA round (the first version) left corpus recoverable and is too weak a test."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    cf, ca = np.asarray(corpus_fit), np.asarray(corpus_a)
    bf = (y_fit == 0) & (cf != "") & (cf != "None")
    ba = (y_a == 0) & (ca != "") & (ca != "None")
    classes = np.unique(cf[bf])
    if len(classes) < 2 or ba.sum() < 20:
        return {"eer_before": None, "eer_after": None, "rounds": 0, "directions": 0}
    keep_a = np.isin(ca, classes) & ba

    def refit_eer(F_fit, F_a):
        clf = LogisticRegression(max_iter=3000, C=1.0, class_weight="balanced", random_state=seed).fit(F_fit, y_fit)
        s = clf.decision_function(F_a)
        return eer(s[y_a == 0], s[y_a == 1])

    def probe_adv(F_fit, F_a):
        pr = LogisticRegression(max_iter=3000, C=0.5, class_weight="balanced", random_state=seed).fit(F_fit[bf], cf[bf])
        return balanced_accuracy_score(ca[keep_a], pr.predict(F_a[keep_a])) - 1.0 / len(classes), pr

    Nf, Na = E_fit.astype(np.float64), E_a.astype(np.float64)
    before = refit_eer(Nf, Na)
    adv0, _ = probe_adv(Nf, Na)
    P = np.eye(Nf.shape[1])
    rounds, adv = 0, adv0
    for _ in range(max_rounds):
        adv, pr = probe_adv(Nf, Na)
        if adv < stop_advantage:
            break
        W = pr.coef_.T if pr.coef_.shape[0] > 1 else pr.coef_.T   # (d, K) or (d, 1)
        Q, _ = np.linalg.qr(W)
        Pn = np.eye(Nf.shape[1]) - Q @ Q.T
        Nf, Na, P = Nf @ Pn, Na @ Pn, P @ Pn
        rounds += 1
    adv_after, _ = probe_adv(Nf, Na)
    after = refit_eer(Nf, Na)
    # control: removing the same NUMBER of directions at random (5 draws) measures collateral damage
    # that has nothing to do with corpus identity; the guard compares against this, not the intact EER
    d, k = E_fit.shape[1], int(d_removed := (E_fit.shape[1] - np.linalg.matrix_rank(P, tol=1e-6)))
    rnd = []
    for r_ in range(5):
        R, _ = np.linalg.qr(np.random.default_rng(seed + r_).normal(size=(d, max(k, 1))))
        Pr = np.eye(d) - R @ R.T
        rnd.append(refit_eer(E_fit.astype(np.float64) @ Pr, E_a.astype(np.float64) @ Pr))
    after_random = float(np.mean(rnd)) if k else float(before)
    return {"eer_before": round(float(before), 4), "eer_after": round(float(after), 4), "eer_after_random_null": round(after_random, 4),
            "ratio_vs_random": round(float(after / max(after_random, 1e-6)), 3), "rounds": rounds,
            "directions": int(Nf.shape[1] - np.linalg.matrix_rank(P, tol=1e-6)), "corpus_probe_advantage_before": round(float(adv0), 4),
            "corpus_probe_advantage_after": round(float(adv_after), 4), "ratio": round(float(after / max(before, 1e-6)), 3),
            "method": "INLP (iterative nullspace projection), linear corpus probe on bona fide train-val, evaluated on calib-a bona fide; "
                      "ratio_vs_random = EER after corpus nulling / EER after nulling the same number of random directions"}


def evaluate_head(model, run: dict, banks: dict, feats: dict) -> dict:
    """banks: {'calib': Bank6, 'deveval': Bank6|None, 'replay': Bank6|None}; feats: same keys -> (N,L,2D)."""
    cb, cf = banks["calib"], feats["calib"]
    s = score(model, cf)
    idx = cb.index
    lab = np.array([r["label"] for r in idx])
    sub = np.array([r["sub_split"] for r in idx])
    y = lab != "bonafide"
    a, bb = sub == "calib-a", sub == "calib-b"
    # operating point on a calib-b bona fide pool with at most MAX_CONSTRUCTED_SHARE constructed speech
    pool = cap_constructed(list(np.where(bb & ~y)[0]), idx, MAX_CONSTRUCTED_SHARE)
    thr = threshold(s[pool])
    corpus = np.array([r.get("corpus") or "" for r in idx])
    group = np.array([r.get("group") or "" for r in idx])
    fam = np.array([r.get("architecture_family") or "" for r in idx])
    gen = np.array([r.get("generator") or "" for r in idx])
    trained_gens = set(run.get("trained_generators", []))
    res = {"tau": thr, "eer_calib_a": eer(s[a & ~y], s[a & y]), "bonafide_rejection_by_corpus": {}, "bonafide_rejection_by_group": {},
           "spoof_acceptance_by_family": {}, "spoof_acceptance_by_group": {}}
    for c in sorted(set(corpus[a & ~y])):
        res["bonafide_rejection_by_corpus"][c] = _rej(s[a & ~y & (corpus == c)], thr)
    cons = np.array([construction(r.get("corpus")) or "" for r in idx])
    res["bonafide_rejection_by_construction"] = {k: _rej(s[a & ~y & (cons == k)], thr) for k in ("natural-utterance", "constructed-isolated-clips")}
    for g in sorted(set(group[a])):
        res["bonafide_rejection_by_group"][g] = _rej(s[a & ~y & (group == g)], thr)
        if (a & y & (group == g)).any():
            res["spoof_acceptance_by_group"][g] = _acc(s[a & y & (group == g)], thr)
    unseen = {}
    for f in sorted(set(fam[a & y])):
        m = a & y & (fam == f)
        r = _acc(s[m], thr)
        r["seen_in_training"] = bool(set(gen[m]) & trained_gens)
        res["spoof_acceptance_by_family"][f] = r
        if not r["seen_in_training"]:
            unseen[f] = r["rate"]
    # dev-eval families (Phase 5 FINAL families, research families on non-matching speakers)
    if banks.get("deveval") is not None:
        db, df = banks["deveval"], feats["deveval"]
        sd = score(model, df)
        dgen = np.array([r.get("generator") or "" for r in db.index])
        dfam = np.array([r.get("architecture_family") or "" for r in db.index])
        res["deveval_acceptance_by_generator"] = {}
        for g in sorted(set(dgen)):
            m = dgen == g
            r = _acc(sd[m], thr)
            r["seen_in_training"] = g in trained_gens
            res["deveval_acceptance_by_generator"][g] = r
            if g not in trained_gens:
                key = f"{dfam[m][0]}:{g}"
                unseen[key] = r["rate"]
    # replay
    if banks.get("replay") is not None:
        rb, rf = banks["replay"], feats["replay"]
        sr = score(model, rf)
        rl = np.array([r["label"] for r in rb.index])
        res["replay"] = {"flagged_physical_replays": _rej(sr[rl == "replay"], thr), "flagged_replay_sources": _rej(sr[rl == "bonafide"], thr)}
        res["replay"]["gap"] = round(res["replay"]["flagged_physical_replays"]["rate"] - res["replay"]["flagged_replay_sources"]["rate"], 4)
    # shortcut diagnostics on bona fide calib windows, at three levels: raw backbone, learned projection, final embedding
    E = score(model, cf, embed=True)
    bona = ~y
    res["corpus_probe_embedding"] = probe(E[bona], list(corpus[bona]))
    raw = np.asarray(cf, np.float32).mean(1)
    res["corpus_probe_backbone"] = probe(raw[bona], list(corpus[bona]))
    if getattr(model, "proj", None) is not None:
        Pj = score(model, cf, embed="proj")
        res["corpus_probe_projection"] = probe(Pj[bona], list(corpus[bona]))
    # natural-utterance corpora only (VCTK vs LibriSpeech: same read-sentence content, different device/
    # channel). The 5-corpus probe also separates digit/word-string CONTENT from sentences, which any
    # embedding that keeps phonetic content will do; this isolates the recording-channel shortcut.
    nat = bona & np.array([construction(c or None) == "natural-utterance" for c in corpus])
    res["corpus_probe_natural_embedding"] = probe(E[nat], list(corpus[nat]))
    res["corpus_probe_natural_backbone"] = probe(raw[nat], list(corpus[nat]))
    if getattr(model, "proj", None) is not None:
        res["corpus_probe_natural_projection"] = probe(Pj[nat], list(corpus[nat]))
    # corpus dependence of spoof separability (train-val fit, calib-a test)
    tb, tf = banks.get("train"), feats.get("train")
    if tb is not None:
        tv = np.array([i for i, r in enumerate(tb.index) if r["sub_split"] == "train-val"])
        if len(tv):
            E_fit = score(model, tf, ids=tv, embed=True)
            y_fit = np.array([tb.index[i]["label"] != "bonafide" for i in tv]).astype(int)
            c_fit = [str(tb.index[i].get("corpus") or "") if tb.index[i]["label"] == "bonafide" else "" for i in tv]
            c_a = [str(corpus[i]) if not y[i] else "" for i in np.where(a)[0]]
            res["corpus_dependence"] = corpus_dependence(E_fit, y_fit, E[a], y[a].astype(int), c_fit, c_a)
    # constructed (isolated clips joined) vs natural utterances: can the detector's representation tell them apart?
    res["construction_probe_embedding"] = probe(E[bona], list(cons[bona]))
    res["construction_probe_backbone"] = probe(raw[bona], list(cons[bona]))
    if getattr(model, "proj", None) is not None:
        res["construction_probe_projection"] = probe(Pj[bona], list(cons[bona]))
    res["separability"] = silhouettes(E, {"label": lab, "corpus_bonafide": np.where(bona, corpus, None),
                                          "speaker_bonafide": np.array([r.get("speaker") if r["label"] == "bonafide" else None for r in idx], dtype=object),
                                          "channel_group": group, "generator_spoof": np.where(y, gen, None),
                                          "construction_bonafide": np.where(bona, cons, None)})
    wc = max(v["rate"] for v in res["bonafide_rejection_by_corpus"].values()) if res["bonafide_rejection_by_corpus"] else float("nan")
    res["dev_metrics"] = {"unseen_family_acceptance": max(unseen.values()) if unseen else float("nan"),
                          "worst_corpus_bonafide_rejection": wc,
                          "telephone_bonafide_rejection": res["bonafide_rejection_by_group"].get("telephone", {}).get("rate", float("nan")),
                          "corpus_probe_advantage": res["corpus_probe_embedding"].get("advantage", float("nan")),
                          "corpus_probe_projection_advantage": res.get("corpus_probe_projection", {}).get("advantage"),
                          "corpus_probe_natural_advantage": res["corpus_probe_natural_embedding"].get("advantage"),
                          "unseen_families": unseen}
    return res
