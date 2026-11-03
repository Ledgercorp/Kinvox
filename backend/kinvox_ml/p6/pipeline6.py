"""Phase 6 decision pipeline: champion head -> calibrated LLR -> profiles -> streaming -> evidence.

    python -m kinvox_ml.p6.pipeline6 fit <run_dir>      # fits everything on CALIB, writes champion_p6/bundle.json fields
    python -m kinvox_ml.p6.pipeline6 stream-dev         # streaming evaluation on sess_dev -> docs/eval/phase6/streaming_dev.json

Every quantity is fitted on development data only:
    window LLR      Platt scaling of the head logit on calib-a windows (class-balanced), so
                    llr ~ log p(x|spoof)/p(x|bona fide)
    tau_cm          per profile, the bona fide rejection target on calib-b windows (bar: 5/5/10 %)
    tau_spk         per profile, the impostor-acceptance target on calib-b clean non-target trials
                    (AS-norm TitaNet, cohort = TRAIN enrolments)
    stream params   per budget (0.05 and 0.20 warnings per genuine call), fitted on sess_dev calls
                    whose speaker / target is calib-a, reported on calib-b calls
Clip decision (monotonic): ACCEPT iff detectors available AND speaker >= tau_spk AND cm_llr < tau_cm.
Speaker similarity never lowers the spoof evidence and never overrides it.
"""

from __future__ import annotations

import collections
import json
import sys
from pathlib import Path

import numpy as np

from ..evaluation.metrics import rate
from ..registry import BACKEND
from . import streaming
from .bank6 import Bank6
from .eval6 import threshold
from .heads import cap_constructed, load_head, score
from .registry6 import MAX_CONSTRUCTED_SHARE, construction
from .speaker6 import FAR_TARGETS, half, load_enrol, scores as spk_scores, trials as spk_trials

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"
PROFILES = {"STANDARD": {"bpcer": 0.05, "far": FAR_TARGETS["STANDARD"], "budget": 0.05},
            "IDENTITY": {"bpcer": 0.05, "far": FAR_TARGETS["IDENTITY"], "budget": 0.05},
            "GUARDIAN": {"bpcer": 0.10, "far": FAR_TARGETS["GUARDIAN"], "budget": 0.20}}


def platt(s: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e4, class_weight="balanced", max_iter=5000).fit(s[:, None], y.astype(int))
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def llr_of(s, cal: dict) -> np.ndarray:
    return cal["a"] * np.asarray(s, float) + cal["b"]


def _feats(bank: str, backbone: str):
    return np.load(BACKEND / "p6_cache" / (bank if bank.startswith("sess_") else f"bank_{bank}") / f"feat_{backbone}.npy", mmap_mode="r")


def session_llrs(model, backbone: str, cal: dict, name: str = "sess_dev") -> dict[str, dict]:
    b = Bank6(name)
    s = llr_of(score(model, _feats(name, backbone)), cal)
    calls = collections.OrderedDict()
    for i, r in enumerate(b.index):
        c = calls.setdefault(r["session"], {"meta": r, "llr": []})
        c["llr"].append(float(s[i]))
    return calls


def _call_half(meta: dict) -> str:
    return half(meta.get("speaker") or meta["session"])


def fit_stream(calls: dict, budget: float, fit_half: str = "calib-a") -> tuple[streaming.StreamParams, dict]:
    # the false-warning budget is fitted on NATURAL genuine calls (constructed digit/command strings are
    # reported separately, never presented as conversation)
    gen = [np.array(c["llr"]) for c in calls.values() if c["meta"]["kind"] == "genuine" and _call_half(c["meta"]) == fit_half
           and construction(c["meta"].get("corpus")) != "constructed-isolated-clips"]
    att = [np.array(c["llr"]) for c in calls.values() if c["meta"]["kind"] == "clone-call" and _call_half(c["meta"]) == fit_half]
    return streaming.fit_params(gen, att, budget)


def stream_report(calls: dict, p: streaming.StreamParams, test_half: str | None = "calib-b") -> dict:
    by = collections.defaultdict(list)
    for c in calls.values():
        if test_half and _call_half(c["meta"]) != test_half:
            continue
        kind = c["meta"]["kind"]
        m = streaming.call_metrics(streaming.run(c["llr"], p).states, p, attack=kind == "clone-call")
        m.update({"session": c["meta"]["session"], "group": c["meta"].get("group"), "generator": c["meta"].get("generator"),
                  "speaker": c["meta"].get("speaker"), "corpus": c["meta"].get("corpus")})
        by[kind].append(m)
    out = {}
    allg = by.get("genuine", [])
    g = [m for m in allg if construction(m.get("corpus")) != "constructed-isolated-clips"]
    gc = [m for m in allg if construction(m.get("corpus")) == "constructed-isolated-clips"]
    if gc:
        out["genuine_constructed"] = {"calls": len(gc), "calls_with_warning": rate(sum(m["warning_events"] > 0 for m in gc), len(gc)),
                                      "note": "constructed digit/command strings: challenge-domain, not conversation"}
    if g:
        warned = sum(m["warning_events"] > 0 for m in g)
        mins = sum(m["duration_s"] for m in g) / 60
        out["genuine"] = {"calls": len(g), "calls_with_warning": rate(warned, len(g)),
                          "warnings_per_minute": round(sum(m["warning_events"] for m in g) / mins, 4) if mins else None,
                          "watch_blips_per_call": round(float(np.mean([m["watch_events"] for m in g])), 3),
                          "by_group": {k: rate(sum(m["warning_events"] > 0 for m in g if m["group"] == k), sum(1 for m in g if m["group"] == k))
                                       for k in sorted({m["group"] for m in g})}}
    a = by.get("clone-call", [])
    if a:
        ts = [m["t_suspicious"] for m in a if m["t_suspicious"] is not None]
        th = [m["t_high_risk"] for m in a if m["t_high_risk"] is not None]
        out["clone"] = {"calls": len(a), "reached_suspicious": rate(len(ts), len(a)),
                        "reached_suspicious_within_10s": rate(sum(t <= 10 for t in ts), len(a)),
                        "median_time_to_watch": float(np.median([m["t_watch"] for m in a if m["t_watch"] is not None])) if any(m["t_watch"] for m in a) else None,
                        "median_time_to_suspicious": float(np.median(ts)) if ts else None,
                        "median_time_to_high_risk": float(np.median(th)) if th else None,
                        "seconds_fooled_p90": float(np.percentile([m["seconds_fooled"] for m in a], 90)),
                        "by_generator": {k: rate(sum(m["detected"] for m in a if m["generator"] == k), sum(1 for m in a if m["generator"] == k))
                                         for k in sorted({m["generator"] for m in a})}}
    au = by.get("automation", [])
    if au:
        out["automation"] = {"calls": len(au), "reached_suspicious": rate(sum(m["t_suspicious"] is not None for m in au), len(au)),
                             "note": "benign automation SHOULD be recognised as synthetic; policy labels it BENIGN_AUTOMATION unless it claims an enrolled identity"}
    out["calls"] = {k: v for k, v in by.items()}
    return out


def fit(run_dir: str) -> dict:
    run_dir = Path(run_dir)
    exp = json.loads((run_dir / "experiment.json").read_text())
    bb = exp["backbone"]
    cf = _feats("calib", bb)
    model = load_head(run_dir, cf.shape[1:])
    cb = Bank6("calib")
    s = score(model, cf)
    y = np.array([r["label"] != "bonafide" for r in cb.index])
    sub = np.array([r["sub_split"] for r in cb.index])
    a, b = sub == "calib-a", sub == "calib-b"
    ca, cbb = platt(s[a], y[a])
    cal = {"a": ca, "b": cbb, "fitted_on": "calib-a windows"}
    llr = llr_of(s, cal)
    en, coh, en_hash = load_enrol()
    t = spk_trials(cb, en)
    sc = spk_scores(cb, t, en, coh)
    group = np.array([cb.index[i]["group"] for i in t["row"]])
    halfs = np.array([half(c) for c in t["claimed"]])
    neg = sc["asnorm"][(halfs == "calib-b") & (t["kind"] == "nontarget") & (group == "clean")]
    profiles = {}
    calls = session_llrs(model, bb, cal) if (BACKEND / "p6_cache" / "sess_dev" / f"feat_{bb}.npy").exists() else None
    for name, pr in PROFILES.items():
        pool = cap_constructed(list(np.where(b & ~y)[0]), cb.index, MAX_CONSTRUCTED_SHARE)
        tau_cm = threshold(llr[pool], pr["bpcer"])
        tau_spk = float(np.quantile(neg, 1 - pr["far"], method="higher"))
        prof = {"tau_cm_llr": tau_cm, "tau_spk_asnorm": tau_spk, "bpcer_target": pr["bpcer"], "far_target": pr["far"],
                "stream_budget_warnings_per_call": pr["budget"], "impostor_trials_for_tau_spk": int(len(neg))}
        if calls is not None:
            p, grid = fit_stream(calls, pr["budget"])
            prof["stream"] = p.to_dict()
            prof["stream_fit"] = {"fitted_on": "sess_dev calib-a calls", "grid_rows": len(grid["grid"])}
        profiles[name] = prof
    return {"backbone": bb, "run": str(run_dir.relative_to(BACKEND)), "checkpoint_hash": exp["checkpoint_hash"], "mode": exp["mode"],
            "training_commercial_safe": exp["training_commercial_safe"], "calibration": cal, "profiles": profiles,
            "speaker": {"model": "titanet-large", "method": "asnorm", "cohort_sha256": en_hash, "cohort_speakers": int(len(coh))},
            "calib_index_sha256": cb.meta["index_sha256"]}


def decide_clip(profile: dict, cm_llr: float | None, spk: float | None, available: bool = True) -> str:
    if not available or cm_llr is None or spk is None or not np.isfinite(cm_llr) or not np.isfinite(spk):
        return "REJECT_UNAVAILABLE"
    if cm_llr >= profile["tau_cm_llr"]:
        return "REJECT_SPOOF"          # spoof evidence wins regardless of speaker similarity
    if spk < profile["tau_spk_asnorm"]:
        return "REJECT_SPEAKER"
    return "ACCEPT"


def stream_dev(track: str = "deployment") -> Path:
    """Streaming evaluation of one frozen champion track on sess_dev (development calls)."""
    from .champion6 import track_dir

    bundle = json.loads((track_dir(track) / "bundle.json").read_text())
    bb = bundle["backbone"]
    model = load_head(BACKEND / bundle["run"], _feats("calib", bb).shape[1:])
    calls = session_llrs(model, bb, bundle["calibration"])
    res = {"bundle_id": bundle.get("bundle_id"), "profiles": {}}
    for name, prof in bundle["profiles"].items():
        p = streaming.StreamParams(**prof["stream"])
        rep = stream_report(calls, p)
        rep.pop("calls")
        res["profiles"][name] = {"params": prof["stream"], "calib_b_calls": rep}
    st = res["profiles"]["STANDARD"]["calib_b_calls"]
    res["summary"] = {"clone_time_to_suspicious": st.get("clone", {}).get("median_time_to_suspicious"),
                      "genuine_calls_with_warning": st.get("genuine", {}).get("calls_with_warning")}
    # single-window robustness: inject one extreme window into every genuine call
    p = streaming.StreamParams(**bundle["profiles"]["STANDARD"]["stream"])
    # A spike "causes" HIGH_RISK only if the same call does NOT reach it without the spike. Reporting
    # the spiked count alone conflates the state machine's single-frame behaviour with ordinary
    # detector false positives on calls whose own windows already lean spoof.
    gen = [c for c in calls.values() if c["meta"]["kind"] == "genuine"]
    hi = lambda llr: "HIGH_RISK" in streaming.run(llr, p).states
    base = [hi(np.asarray(c["llr"])) for c in gen]
    spiked = [hi(np.r_[np.asarray(c["llr"])[:3], [p.llr_clip * 10], np.asarray(c["llr"])[3:]]) for c in gen]
    res["genuine_high_risk_without_spike"] = rate(sum(base), len(gen))
    res["single_spike_high_risk"] = rate(sum(spiked), len(gen))
    res["single_spike_high_risk_attributable"] = rate(sum(b and not a for a, b in zip(base, spiked)), len(gen))
    res["track"], res["champion"], res["backbone"] = track, bundle.get("name"), bb
    p_out = DOCS / f"streaming_dev_{track}.json"
    p_out.write_text(json.dumps(res, indent=1, default=float))
    return p_out


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        print(json.dumps(fit(sys.argv[2]), indent=1, default=float))
    elif sys.argv[1] == "stream-dev":
        print(stream_dev(sys.argv[2] if len(sys.argv) > 2 else "deployment"))
