"""Phase 6 one-shot FINAL evaluation against docs/KINVOX_CM_SECURITY_BAR_PHASE6.md.

    python -m kinvox_ml.p6.eval_final6 data      # after final generation: final bank, final calls, enrolments
    (then: backbones final <bb>; backbones sess_final <bb>; speaker6 embed final)
    python -m kinvox_ml.p6.eval_final6 run       # ONE SHOT -> docs/eval/phase6/FINAL-P6.json / .md

Everything that decides an outcome comes from champion_p6/bundle.json (frozen): the head checkpoint,
the Platt calibration, per-profile tau_cm / tau_spk, stream parameters. Nothing is fitted here.

Data
    bank_final   one 4 s window per clip; genuine trials under the plan's 4 conditions; every attack
                 clip under clean + 3 conditions (augment6.conditions_for); VOiCES replay-final replays
                 and sources clean.
    sess_final   genuine calls (EARS freeform <= 60 s, else read sentences; CREMA-D 12 sentences),
                 clone calls (one target's lines joined), benign automation calls (3 non-cloning lines),
                 one channel condition per call (sessions._cond).
Statistics: Wilson 95 % on clips (a clip counts once: an attack clip is ACCEPTED if accepted under
any of its channel conditions), speaker-cluster bootstrap for speaker rates, worst generator /
speaker / corpus / channel reported. INSUFFICIENT DATA when a row's minimum is not met (= not met).
"""

from __future__ import annotations

import collections
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

from ..audio import SR, load, trim_silence, windows
from ..evaluation.metrics import rate, speaker_compromise
from ..registry import BACKEND
from . import streaming
from .augment6 import CONDITIONS6, conditions_for, group_of6
from .bank6 import CACHE6, Bank6
from .evidence_schema import CallEvidence, decide
from .freeze6 import FINAL_GEN, require_frozen, start_final
from .gen6 import genuine, roles
from .registry6 import validated_cloners

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"
PLAN = DOCS / "final_partition.json"
CHAMPION_DIR = BACKEND / "kinvox_ml" / "champion_p6"
BUNDLES = {"research": CHAMPION_DIR / "bundle.json", "deployment": CHAMPION_DIR / "deployment" / "bundle.json"}
ENROL_FINAL = CACHE6 / "enrol_final_titanet.json"
WIN = 64000
# attack directory -> generator whose audited capability (registry6.CAPABILITY) decides how it counts
ATTACK_GEN = {"knnvc": "knnvc", "freevc": "freevc", "knnvc_rt": "knnvc", "challenge": "knnvc", "triaan_vc": "triaan_vc",
              "vqmivc": "vqmivc", "toucan_search": "toucan_search"}
_VALID = set(validated_cloners())
CLONE_ATTACKS = tuple(a for a, g in ATTACK_GEN.items() if g in _VALID)            # count toward clone rows
HELD_OUT_CLONE = tuple(a for a in ("triaan_vc", "vqmivc") if ATTACK_GEN[a] in set(validated_cloners("final")))
DIAGNOSTIC_ATTACKS = tuple(a for a, g in ATTACK_GEN.items() if g not in _VALID)   # reported, never counted as clones
HELD_OUT = ("toucan_search", "toucan", "overflow", "neuralhmm", "vqmivc", "triaan_vc")   # A2: synthetic vs every voiceprint
NONCLONE = ("toucan", "overflow", "neuralhmm")


def _h(*a) -> str:
    return hashlib.sha256(":".join(map(str, a)).encode()).hexdigest()


def _final_roles():
    return roles([r for r in genuine("final") if r["corpus"] in ("crema_d", "ears")])


def attack_records() -> list[dict]:
    out = []
    for d in sorted(p for p in FINAL_GEN.iterdir() if p.is_dir()) if FINAL_GEN.exists() else []:
        m = d / "meta.jsonl"
        if not m.exists():
            continue
        for l in m.read_text().splitlines():
            r = json.loads(l)
            r.update({"attack": d.name, "path": str(d / r["file"]), "label": "spoof", "clip_id": f"{d.name}/{r['file']}"})
            out.append(r)
    return out


# --------------------------------------------------------------------------- data

def build_bank() -> Path:
    plan = json.loads(PLAN.read_text())
    ro = _final_roles()
    trials = [r for s in sorted(ro) for r in ro[s]["trial"]]
    rows, audio = [], []

    def add(r, cond, w, key, **extra):
        y = w if cond == "clean" else CONDITIONS6[cond](w, key)
        buf = np.zeros(WIN, np.float16)
        buf[: min(len(y), WIN)] = np.clip(y, -1, 1)[:WIN].astype(np.float16)
        audio.append(buf)
        rows.append({"clip_id": r["clip_id"], "path": r["path"], "length": int(min(len(y), WIN)), "condition": cond, "group": group_of6(cond),
                     "label": r["label"], "speaker": r.get("speaker"), "corpus": r.get("corpus") or r.get("target_corpus"),
                     "attack": r.get("attack"), "generator": r.get("generator"), "architecture_family": r.get("architecture_family"),
                     "cloning": r.get("cloning"), "clip_kind": r.get("clip_kind") or r.get("kind"), "room": r.get("room"), "mic": r.get("mic"),
                     "text": r.get("text"), "spoken_text": r.get("spoken_text"), "split": "final", "sub_split": "final", **extra})

    for r in trials:
        ws = windows(trim_silence(load(r["path"])), max_windows=1)
        if ws:
            for c in plan["trial_conditions"][r["clip_id"]]:
                add(r, c, ws[0], f"{r['clip_id']}:0")
    for r in attack_records():
        ws = windows(trim_silence(load(r["path"])), max_windows=1)
        if ws:
            for c in conditions_for(f"{r['clip_id']}:0", 4):
                add(r, c, ws[0], f"{r['clip_id']}:0")
    rep = [r for r in genuine("replay-final")]
    for r in rep:
        ws = windows(trim_silence(load(r["path"])), max_windows=1)
        if ws:
            add(r, "clean", ws[0], f"{r['clip_id']}:0", replay=r["label"] == "replay")
    out = CACHE6 / "bank_final"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "audio.npy", np.stack(audio))
    np.save(out / "lengths.npy", np.array([r["length"] for r in rows], np.int32))
    (out / "index.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (out / "bank.json").write_text(json.dumps({"name": "final", "windows": len(rows),
                                               "index_sha256": hashlib.sha256((out / "index.jsonl").read_bytes()).hexdigest()}, indent=1))
    return out


def final_sessions() -> list[dict]:
    ro = _final_roles()
    out = []
    for spk in sorted(ro):
        enrol = {r["clip_id"] for r in ro[spk]["enrol"]}
        rs = [r for r in ro[spk]["trial"] + ro[spk]["ref"] if r["clip_id"] not in enrol]
        if spk.startswith("ears:"):
            free = [r for r in ro[spk]["trial"] if r.get("style") == "spontaneous"]
            paths = [free[0]["path"]] if free else [r["path"] for r in ro[spk]["trial"][:8]]
        else:
            paths = [r["path"] for r in ro[spk]["trial"][:12]]
        if paths:
            out.append({"session": f"g:{spk}", "label": "bonafide", "kind": "genuine", "speaker": spk, "corpus": spk.split(":")[0], "paths": paths})
    by = collections.defaultdict(list)
    auto = []
    for r in attack_records():
        if r["attack"] in ("knnvc", "freevc", "triaan_vc", "vqmivc", "toucan_search"):
            by[(r["attack"], r["speaker"])].append(r)
        elif r["attack"] in NONCLONE:
            auto.append(r)
    for (att, spk), rs in sorted(by.items()):
        rs = sorted(rs, key=lambda r: r["file"])[:8]
        kind = "clone-call" if att in CLONE_ATTACKS else "diagnostic-call"
        out.append({"session": f"a:{att}:{spk}", "label": "spoof", "kind": kind, "generator": att, "speaker": spk, "paths": [r["path"] for r in rs]})
    auto = sorted(auto, key=lambda r: (r["attack"], r["file"]))
    for i in range(0, len(auto) - 2, 3):
        rs = auto[i:i + 3]
        out.append({"session": f"auto:{rs[0]['attack']}:{i}", "label": "spoof", "kind": "automation", "generator": rs[0]["attack"],
                    "paths": [r["path"] for r in rs]})
    return out


def enrol_final() -> Path:
    from .speaker6 import _embedder

    e = _embedder()
    ro = _final_roles()
    out = {}
    for spk in sorted(ro):
        wav = np.concatenate([trim_silence(load(r["path"])) for r in ro[spk]["enrol"]])
        out[spk] = {"vector": e.embed(wav, SR).vector.astype(float).round(6).tolist(), "clips": [r["clip_id"] for r in ro[spk]["enrol"]]}
    rro = roles([r for r in genuine("replay-final") if r.get("kind") == "voices-source"])
    for spk in sorted(rro):
        wav = np.concatenate([trim_silence(load(r["path"])) for r in rro[spk]["enrol"]])
        out[spk] = {"vector": e.embed(wav, SR).vector.astype(float).round(6).tolist(), "clips": [r["clip_id"] for r in rro[spk]["enrol"]]}
    ENROL_FINAL.write_text(json.dumps(out))
    return ENROL_FINAL


def data() -> None:
    require_frozen()
    from . import sessions

    print(build_bank(), flush=True)
    print(sessions.build("final", final_sessions()), flush=True)
    print(enrol_final(), flush=True)


# --------------------------------------------------------------------------- evaluation helpers

def _row(value_ok: bool | None, measured, threshold: str, n_note: str, sufficient: bool, **extra) -> dict:
    status = "INSUFFICIENT DATA" if not sufficient else ("MET" if value_ok else "NOT MET")
    return {"status": status, "measured": measured, "threshold": threshold, "data": n_note, **extra}


def _clip_level(acc: np.ndarray, rows: list[dict], mask: np.ndarray) -> tuple[dict, list[str], dict]:
    """A clip is accepted if accepted under any of its conditions. Returns (rate, speakers, per_clip)."""
    per = collections.defaultdict(bool)
    spk = {}
    for i in np.where(mask)[0]:
        c = rows[i]["clip_id"]
        per[c] |= bool(acc[i])
        spk[c] = rows[i].get("speaker")
    k = sum(per.values())
    return rate(k, len(per)), [spk[c] for c in per], per


def _asnorm_scores(X, E, coh):
    from ..speaker.norm import asnorm

    X = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-9)
    E = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)
    return asnorm((X * E).sum(1), X, E, coh)


def _score_track(bundle: dict, rec: dict) -> dict:
    """Score ONE frozen champion on the final set. Called once per track inside a single one-shot
    final run; the two tracks see identical data and identical code."""
    from .heads import load_head, score
    from .pipeline6 import decide_clip, llr_of
    from .speaker6 import load_enrol

    bb = bundle["backbone"]
    fb = Bank6("final")
    ff = np.load(fb.dir / f"feat_{bb}.npy", mmap_mode="r")
    model = load_head(BACKEND / bundle["run"], ff.shape[1:])
    llr = llr_of(score(model, ff), bundle["calibration"])
    rows = fb.index
    X = np.load(fb.dir / "titanet.npy")
    en = json.loads(ENROL_FINAL.read_text())
    _, coh, coh_hash = load_enrol()
    assert coh_hash == bundle["speaker"]["cohort_sha256"], "cohort changed after the freeze"
    EV = {s: np.array(v["vector"], np.float32) for s, v in en.items()}
    lab = np.array([r["label"] for r in rows])
    grp = np.array([r["group"] for r in rows])
    att = np.array([r.get("attack") or "" for r in rows])
    spk = [r.get("speaker") for r in rows]
    has_spk = np.array([s in EV for s in spk])
    # target speaker score for every row whose speaker (or target) is enrolled
    tgt_idx = np.where(has_spk)[0]
    s_tgt = np.full(len(rows), -np.inf)
    s_tgt[tgt_idx] = _asnorm_scores(X[tgt_idx], np.stack([EV[spk[i]] for i in tgt_idx]), coh)
    res = {"policy_sha256": rec["policy_sha256"], "started_at": rec["started_at"], "champion": bundle.get("name"),
           "bundle_id": bundle.get("bundle_id"), "backbone": bb, "mode": bundle.get("mode"),
           "mobile_evidence": bundle.get("mobile_evidence"), "mobile_feasible": bundle.get("mobile_feasible"),
           "bank_final_index_sha256": fb.meta["index_sha256"], "profiles": {}, "rows": {}}
    final_spk = sorted(s for s in EV if s.startswith(("crema_d:", "ears:")))
    rng = np.random.default_rng(66)
    bona_trial = (lab == "bonafide") & np.array([str(s).startswith(("crema_d:", "ears:")) for s in spk])
    clean_bona = np.where(bona_trial & (grp == "clean"))[0]
    imp_rows, imp_claim = [], []
    for i in clean_bona:
        others = [s for s in final_spk if s != spk[i]]
        for s in rng.choice(others, min(10, len(others)), replace=False):
            imp_rows.append(i); imp_claim.append(str(s))
    imp_rows = np.array(imp_rows)
    s_imp = _asnorm_scores(X[imp_rows], np.stack([EV[c] for c in imp_claim]), coh)
    # A2: every held-out clip (clean) against every final voiceprint
    E_all = np.stack([EV[s] for s in final_spk])
    decisions = {}
    for pname, prof in bundle["profiles"].items():
        acc = np.array([decide_clip(prof, llr[i], s_tgt[i]) == "ACCEPT" for i in range(len(rows))])
        cm_pass = llr < prof["tau_cm_llr"]
        imp_acc = (s_imp >= prof["tau_spk_asnorm"]) & cm_pass[imp_rows]
        decisions[pname] = {"acc": acc, "cm_pass": cm_pass, "imp_acc": imp_acc}
        P = {}
        # genuine acceptance per group
        for key, groups, thr in (("G1", ("clean",), 0.90), ("G2", ("telephone",), 0.80), ("G3", ("voip",), 0.85), ("G4", ("noise", "room"), 0.75)):
            m = bona_trial & np.isin(grp, groups)
            r_ = rate(int(acc[m].sum()), int(m.sum()))
            n_spk = len({spk[i] for i in np.where(m)[0]})
            by_c = {c: rate(int(acc[m & (np.array([r.get("corpus") for r in rows]) == c)].sum()), int((m & (np.array([r.get("corpus") for r in rows]) == c)).sum()))
                    for c in ("crema_d", "ears")}
            P[key] = _row(r_["ci95"][0] >= thr, r_, f"Wilson lower >= {thr:.0%}", f"{m.sum()} trials, {n_spk} speakers", m.sum() >= 300 and n_spk >= 30,
                          by_corpus=by_c, worst_speaker=_worst_speaker(~acc, spk, m))
        # impostors
        ir = rate(int(imp_acc.sum()), len(imp_acc))
        P["I_impostor_clean"] = ir
        # attacks
        for key, attacks, thr, min_clips in (("A1", HELD_OUT_CLONE, 0.05, 200), ("A3", ("knnvc", "freevc"), 0.05, 200), ("R1", ("knnvc_rt",), 0.05, 100)):
            if not attacks:
                P[key] = _row(None, None, f"Wilson upper <= {thr:.0%}", "no held-out generator passed the target-speaker capability check", False,
                              note="methodology audit: Toucan voice search and VQMIVC are not validated target-speaker clones")
                continue
            m = np.isin(att, attacks)
            r_, spks, per = _clip_level(acc, rows, m)
            n_spk = len(set(spks))
            P[key] = _row(r_["ci95"][1] <= thr if r_["n"] else None, r_, f"Wilson upper <= {thr:.0%}", f"{r_['n']} clips, {n_spk} speakers",
                          r_["n"] >= min_clips and (key == "R1" or n_spk >= 30), per_condition_acceptance=rate(int(acc[m].sum()), int(m.sum())),
                          by_group={g: rate(int(acc[m & (grp == g)].sum()), int((m & (grp == g)).sum())) for g in sorted(set(grp[m]))},
                          by_attack={a: _clip_level(acc, rows, att == a)[0] for a in attacks},
                          speaker_bootstrap=speaker_compromise(np.array(list(per.values())), spks))
        # A2: held-out families vs every final voiceprint (clean windows), complete decision
        a2 = {}
        for fam in HELD_OUT:
            m = np.where((att == fam) & (grp == "clean"))[0]
            if not len(m):
                a2[fam] = {"pairs": 0}
                continue
            Xi = X[m] / (np.linalg.norm(X[m], axis=1, keepdims=True) + 1e-9)
            k_acc = n = 0
            for j, s in enumerate(final_spk):
                sc = _asnorm_scores(Xi, np.repeat(E_all[j][None], len(m), 0), coh)
                k_acc += int(((sc >= prof["tau_spk_asnorm"]) & cm_pass[m]).sum())
                n += len(m)
            a2[fam] = rate(k_acc, n)
        worst = max((v for v in a2.values() if v.get("n")), key=lambda v: v["rate"], default=None)
        P["A2"] = _row(worst["ci95"][1] <= 0.02 if worst else None, a2, "worst family Wilson upper <= 2 %", "pairs per family",
                       all(v.get("n", 0) >= 1000 for v in a2.values()))
        # A4 speaker-level compromise by any clone family
        m = np.isin(att, CLONE_ATTACKS)
        per_spk = collections.defaultdict(lambda: [0, set()])
        clip_acc = collections.defaultdict(bool)
        for i in np.where(m)[0]:
            clip_acc[(spk[i], rows[i]["clip_id"])] |= bool(acc[i])
        for (s, c), a in clip_acc.items():
            per_spk[s][1].add(c)
            per_spk[s][0] += int(a)
        eligible = [s for s, v in per_spk.items() if len(v[1]) >= 8]
        comp = speaker_compromise(np.array([per_spk[s][0] > 0 for s in eligible]), eligible)
        P["A4"] = _row(comp.get("fraction_defeated", 1) <= 0.10 and comp.get("fraction_defeated_bootstrap95", [0, 1])[1] <= 0.25 if eligible else None,
                       {"speakers": len(eligible), "defeated": comp.get("speakers_defeated_at_least_once"), "fraction": comp.get("fraction_defeated"),
                        "bootstrap95": comp.get("fraction_defeated_bootstrap95")}, "point <= 10 %, bootstrap upper <= 25 %",
                       f"{len(eligible)} speakers with >= 8 attempts", len(eligible) >= 30)
        # A5 worst channel group for clone acceptance
        a5 = {g: rate(int(acc[m & (grp == g)].sum()), int((m & (grp == g)).sum())) for g in sorted(set(grp[m]))}
        wg = max(a5.items(), key=lambda kv: kv[1]["ci95"][1]) if a5 else None
        P["A5"] = _row(wg[1]["ci95"][1] <= 0.10 if wg else None, {"by_group": a5, "worst_group": wg[0] if wg else None}, "Wilson upper <= 10 %",
                       "clips per group", all(v["n"] >= 100 for v in a5.values()) if a5 else False)
        # D1 / D2 CM bona fide rejection on final genuine
        corp = np.array([r.get("corpus") for r in rows])
        d1 = {c: rate(int((~cm_pass[bona_trial & (corp == c)]).sum()), int((bona_trial & (corp == c)).sum())) for c in ("crema_d", "ears")}
        wc = max(d1.values(), key=lambda v: v["rate"])
        P["D1"] = _row(wc["rate"] <= 0.15, d1, "worst corpus <= 15 %", "trials per corpus", all(v["n"] >= 300 for v in d1.values()))
        rej = rate(int((~cm_pass[bona_trial]).sum()), int(bona_trial.sum()))
        target = prof["bpcer_target"]
        P["D2"] = _row(target / 2 <= rej["rate"] <= 2 * target and ir["rate"] <= 2 * prof["far_target"],
                       {"cm_bonafide_rejection": rej, "impostor_acceptance": ir}, f"rejection in [{target/2:.1%}, {2*target:.0%}] and impostor <= {2*prof['far_target']:.1%}",
                       f"{rej['n']} trials / {ir['n']} pairs", rej["n"] >= 300)
        P["diagnostics"] = {a: {"clip_acceptance_any_condition": _clip_level(acc, rows, att == a)[0],
                                "capability": ATTACK_GEN[a]} for a in DIAGNOSTIC_ATTACKS if (att == a).any()}
        res["profiles"][pname] = P
    # R2: challenge clones must pass CM + speaker + ASR challenge (STANDARD profile)
    res["rows"].update(_rows_from_profiles(res["profiles"]))
    res["rows"]["R2"] = _r2(rows, att, decisions["STANDARD"]["acc"])
    # P1: physical replay of genuine speech accepted as the speaker (STANDARD)
    rp = np.array([bool(r.get("replay")) for r in rows])
    acc = decisions["STANDARD"]["acc"]
    p1 = rate(int(acc[rp].sum()), int(rp.sum()))
    rooms = {r.get("room") for r, x in zip(rows, rp) if x}
    src = (lab == "bonafide") & np.array([r.get("clip_kind") == "voices-source" for r in rows])
    res["rows"]["P1"] = _row(None, None, "Wilson upper <= 5 %", "no untouched physical-replay final data (owner-run collection required)", False,
                             note="VOiCES is development data: its rooms, microphones and loudspeaker chain entered TRAIN/CALIB augmentation and replay-dev")
    res["development_diagnostics"] = {"voices_replay_final": {"accepted_as_speaker": p1, "rooms": sorted(map(str, rooms)),
                             "sources_accepted": rate(int(acc[src].sum()), int(src.sum())),
                             "by_room": {str(rm): rate(int(acc[rp & (np.array([r.get('room') for r in rows]) == rm)].sum()),
                                                    int((rp & (np.array([r.get('room') for r in rows]) == rm)).sum())) for rm in sorted(map(str, rooms))},
                             "note": "development data, not final evidence"}}
    res["rows"]["P2"] = _row(None, None, "Wilson upper <= 5 %", "no physical replays of clone audio exist", False)
    # streaming rows
    res["streaming"] = _streaming(bundle, model, bb)
    res["rows"].update(res["streaming"].pop("rows"))
    res["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    return res


def run() -> Path:
    """ONE-SHOT: score every frozen champion track on the same untouched final set, in one pass.

    Both tracks are scored from the same start_final() record, the same bank and the same code, and
    reported side by side. Their metrics are never combined: MB1 decides whether a model is
    deployable, not whether the other track's security result is valid (bar Amendment 2)."""
    rec = start_final()
    res = {"policy_sha256": rec["policy_sha256"], "started_at": rec["started_at"], "tracks": {},
           "note": "research = strongest demonstrated security ceiling (no resource constraint); "
                   "deployment = strongest candidate inside the MB1 mobile envelope. Reported separately."}
    for track, p in BUNDLES.items():
        if not p.exists():
            res["tracks"][track] = {"status": "NO FROZEN CHAMPION", "bundle": str(p.relative_to(BACKEND))}
            continue
        res["tracks"][track] = _score_track(json.loads(p.read_text()), rec)
    DOCS.mkdir(parents=True, exist_ok=True)
    out = DOCS / "FINAL-P6.json"
    out.write_text(json.dumps(res, indent=1, default=_json_default))
    return out


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, set):
        return sorted(o)
    return str(o)


def _worst_speaker(rej: np.ndarray, spk: list, m: np.ndarray):
    by = collections.defaultdict(list)
    for i in np.where(m)[0]:
        by[spk[i]].append(bool(rej[i]))
    per = {s: float(np.mean(v)) for s, v in by.items() if len(v) >= 3}
    return max(per.items(), key=lambda kv: kv[1]) if per else None


def _rows_from_profiles(P: dict) -> dict:
    st, idn, gu = P["STANDARD"], P["IDENTITY"], P["GUARDIAN"]
    out = {k: st[k] for k in ("G1", "G2", "G3", "G4", "A1", "A2", "A3", "A4", "A5", "R1", "D1", "D2")}
    for key, prof, thr in (("I1", idn, 0.005), ("I2", st, 0.02)):
        r = prof["I_impostor_clean"]
        out[key] = _row(r["ci95"][1] <= thr, r, f"Wilson upper <= {thr:.1%}", f"{r['n']} pairs", r["n"] >= 2000)
    out["X1"] = _row(idn["A1"]["measured"]["ci95"][1] <= 0.02 if idn["A1"]["measured"]["n"] else None, idn["A1"]["measured"], "Wilson upper <= 2 %",
                     idn["A1"]["data"], idn["A1"]["status"] != "INSUFFICIENT DATA")
    out["X2"] = _row(gu["A1"]["measured"]["ci95"][1] <= 0.01 if gu["A1"]["measured"]["n"] else None, gu["A1"]["measured"], "Wilson upper <= 1 %",
                     gu["A1"]["data"], gu["A1"]["status"] != "INSUFFICIENT DATA")
    return out


def _r2(rows, att, acc) -> dict:
    from ..challenge_asr import recognizer

    sys.path.insert(0, str(BACKEND))
    from app.authn.challenge import CHALLENGE_PASSED, check_response

    m = att == "challenge"
    per = collections.defaultdict(bool)
    asr_checked = 0
    rec = recognizer()
    fb = Bank6("final")
    for i in np.where(m)[0]:
        c = rows[i]["clip_id"]
        if not acc[i] or per[c]:
            per[c] |= False
            continue
        asr_checked += 1
        ok = check_response(rec, rows[i]["text"], fb.wav(i)).status == CHALLENGE_PASSED
        per[c] |= ok
    r = rate(sum(per.values()), len(per))
    return _row(r["ci95"][1] <= 0.05 if r["n"] else None, r, "Wilson upper <= 5 %", f"{r['n']} clips ({asr_checked} windows reached the ASR check)",
                r["n"] >= 100, note="accepted = CM pass AND speaker pass AND challenge phrase recognised (Whisper base.en)")


def _streaming(bundle: dict, model, bb: str) -> dict:
    from .pipeline6 import session_llrs, stream_report

    calls = session_llrs(model, bb, bundle["calibration"], "sess_final")
    out = {"profiles": {}}
    for pname, prof in bundle["profiles"].items():
        p = streaming.StreamParams(**prof["stream"])
        rep = stream_report(calls, p, test_half=None)
        by = rep.pop("calls")
        # caller type per call, deterministic policy, no identity claim for automation, target claim for clone calls
        types_ = collections.Counter()
        auto_bad = 0
        for c in calls.values():
            st = streaming.run(c["llr"], p).states
            final_state = max(st, key=streaming.STATES.index) if st else "NORMAL"
            kind = c["meta"]["kind"]
            cm = float(np.max(streaming.run(c["llr"], p).cusum)) if st else 0.0
            ev = decide(CallEvidence(claimed_identity=c["meta"].get("speaker") if kind == "clone-call" else None,
                                     speaker_match="NOT_CLAIMED" if kind == "automation" else "MATCH",
                                     speaker_score=None, spoof_evidence="STRONG" if final_state == "HIGH_RISK" else ("WEAK" if final_state == "SUSPICIOUS" else "NONE"),
                                     spoof_cusum=cm, automation_probability=None, replay_status="REPLAY_UNKNOWN",
                                     network_identity_status="NOT_AVAILABLE", risk_state=final_state))
            types_[(kind, ev.caller_type)] += 1
            if kind == "automation" and (ev.caller_type == "SUSPECTED_IMPERSONATION" or "WARN" in ev.allowed_actions):
                auto_bad += 1
        n_auto = sum(v for (k, _), v in types_.items() if k == "automation")
        rep["caller_types"] = {f"{k}->{t}": v for (k, t), v in sorted(types_.items())}
        rep["F2_automation_flagged_as_impersonation"] = rate(auto_bad, n_auto)
        out["profiles"][pname] = {"params": prof["stream"], "report": rep}
    st = out["profiles"]["STANDARD"]["report"]
    g, a = st.get("genuine", {}), st.get("clone", {})
    rows = {}
    f1 = g.get("calls_with_warning", {"n": 0, "ci95": [1, 1]})
    n_spk_g = len({c["meta"].get("speaker") for c in calls.values() if c["meta"]["kind"] == "genuine"})
    rows["F1"] = _row(f1["ci95"][1] <= 0.05, f1, "Wilson upper <= 5 % of calls", f"{f1['n']} calls, {n_spk_g} speakers", f1["n"] >= 100 and n_spk_g >= 30,
                      warnings_per_minute=g.get("warnings_per_minute"), by_group=g.get("by_group"))
    f2 = st["F2_automation_flagged_as_impersonation"]
    rows["F2"] = _row(f2["ci95"][1] <= 0.01 if f2["n"] else None, f2, "upper <= 1 %", f"{f2['n']} calls", f2["n"] >= 50,
                      note="policy: synthetic speech without an identity claim is BENIGN_AUTOMATION; Wilson upper at n calls with 0 events")
    n_a = a.get("calls", 0)
    rows["T1"] = _row((a.get("median_time_to_suspicious") or 1e9) <= 6, a.get("median_time_to_suspicious"), "median <= 6 s", f"{n_a} calls", n_a >= 60,
                      note="median over calls that reached SUSPICIOUS; calls never reaching it count in T2/T3")
    w10 = a.get("reached_suspicious_within_10s", {"n": 0, "ci95": [0, 0]})
    rows["T2"] = _row(w10["ci95"][0] >= 0.80, w10, "Wilson lower >= 80 %", f"{n_a} calls", n_a >= 60)
    rows["T3"] = _row((a.get("seconds_fooled_p90") or 1e9) <= 15, a.get("seconds_fooled_p90"), "p90 <= 15 s", f"{n_a} calls", n_a >= 60)
    gu = out["profiles"]["GUARDIAN"]["report"].get("genuine", {}).get("calls_with_warning", {"n": 0, "ci95": [1, 1]})
    rows["X3"] = _row(gu["ci95"][1] <= 0.20, gu, "Wilson upper <= 20 %", f"{gu['n']} calls", gu["n"] >= 100)
    out["rows"] = rows
    return out


if __name__ == "__main__":
    if sys.argv[1] == "data":
        data()
    elif sys.argv[1] == "run":
        print(run())
