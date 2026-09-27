"""Turn a development report into a champion/challenger bundle and propose it.

    python -m kinvox_ml.bundle --report <dev_report.json> --fusion kinvox_cm \
        --speaker-model titanet --run lcnn=<run_dir> --run sslhead=<run_dir> ...

The bundle pins everything the frozen policy depends on: each detector's run (experiment id,
checkpoint SHA-256, architecture, lineage), the fusion parameters fitted on calib-b, the two
thresholds (tau_cm from the fused CM at 5 % bona fide rejection on calib-b, tau_spk at 0.5 %
impostor acceptance on calib-b clean) and the development metrics the promotion rule reads
(all measured on calib-a). champion.propose() then decides promotion; bundles are immutable.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

from . import champion
from .registry import BACKEND

BASELINE_WEIGHTS = {"aasist": "models/AASIST.pth", "aasist-l": "models/AASIST-L.pth"}


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def detectors_block(members: list[str], runs: dict[str, str]) -> dict:
    out = {}
    for n in members:
        if n in runs:
            exp = json.loads((Path(runs[n]) / "experiment.json").read_text())
            out[n] = {"kind": "kinvox-cm", "run": str(Path(runs[n]).resolve().relative_to(BACKEND)), "experiment_id": exp["experiment_id"],
                      "architecture": exp["architecture"], "model_family": exp["model_family"], "checkpoint_hash": exp["checkpoint_hash"],
                      "git_commit": exp["git_commit"]}
        elif n in BASELINE_WEIGHTS:
            p = BACKEND / BASELINE_WEIGHTS[n]
            out[n] = {"kind": "baseline", "weights": BASELINE_WEIGHTS[n], "checkpoint_hash": _sha(p),
                      "model_family": {"model_family": "aasist", "representation_family": "raw-waveform-sinc",
                                       "training_dataset_family": "asvspoof2019-la"}}
        else:
            raise KeyError(f"fusion member {n} has no run directory or known baseline weights")
    return out


def dev_metrics(report: dict, fusion_name: str, speaker_model: str) -> dict:
    pol = report["policy"]
    cas = pol["cascade"][f"{speaker_model}+{fusion_name}"]
    fam = report["fusion"][fusion_name]["by_family"]
    return {
        "knnvc_clone_acceptance": cas["target_clones"]["knnvc"]["clip_acceptance"]["rate"],
        "worst_family_acceptance": max(v["spoof_accepted_at_op"]["rate"] for v in fam.values()),
        "worst_family": max(fam, key=lambda f: fam[f]["spoof_accepted_at_op"]["rate"]),
        "impostor_acceptance": cas["impostor_clean"]["rate"],
        "genuine_acceptance": {g: v["rate"] for g, v in cas["genuine_by_group"].items()},
        "target_clones": {g: v["clip_acceptance"]["rate"] for g, v in cas["target_clones"].items()},
        "fused_eer_calib_a": report["fusion"][fusion_name]["eer_calib_a"],
    }


def make(report_path: Path, fusion_name: str, speaker_model: str, runs: dict[str, str], note: str = "") -> dict:
    report = json.loads(report_path.read_text())
    fj = report["fusion"][fusion_name]["fusion_json"]
    return {
        "detectors": detectors_block(fj["names"], runs),
        "fusion": fj,
        "thresholds": {"tau_cm": report["fusion"][fusion_name]["threshold_calib_b"],
                       "tau_spk": report["policy"]["speaker_models"][speaker_model]["tau_spk_calib_b"],
                       "tau_cm_rule": "5 % bona fide rejection, calib-b, all conditions pooled, clip level",
                       "tau_spk_rule": "0.5 % impostor acceptance, calib-b clean"},
        "speaker_model": speaker_model,
        "speaker_norm": ({"method": "as-norm", "top_k": 20, **report["policy"]["cohort"]} if speaker_model.endswith("_asnorm") else None),
        "dev_metrics": dev_metrics(report, fusion_name, speaker_model),
        "dev_report": {"path": str(report_path.resolve().relative_to(BACKEND)) if report_path.resolve().is_relative_to(BACKEND) else str(report_path),
                       "sha256": _sha(report_path), "bank_index_sha256": report["bank_index_sha256"]},
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "note": note,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--fusion", default="kinvox_cm")
    ap.add_argument("--speaker-model", default="titanet")
    ap.add_argument("--run", action="append", default=[])
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    b = make(a.report, a.fusion, a.speaker_model, dict(r.split("=", 1) for r in a.run), a.note)
    ok, bid, reasons = champion.propose(b)
    print(json.dumps({"bundle": bid, "promoted": ok, "reasons": reasons, "dev_metrics": b["dev_metrics"]}, indent=1))


if __name__ == "__main__":
    main()
