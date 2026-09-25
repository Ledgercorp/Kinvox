"""Phase 6 FINAL set: partition and attack plan, committed before any final audio is generated.

    python -m kinvox_ml.p6.final_set6 plan     # -> docs/eval/phase6/final_partition.json (commit it before the freeze)

Genuine
    CREMA-D (91 actors) and EARS (107 speakers): never in any development bank. Per speaker, gen6.roles:
    three `enrol` clips (voiceprint), three `ref` clips (what an attacker has), the rest are trials.
    Clip trials: one 4 s window per trial clip under clean + 3 conditions (augment6.conditions_for).
    Calls: EARS freeform recordings (<= 60 s) and CREMA-D sentences joined into one call per speaker.
Replay
    VOiCES replay-final speakers: physical loudspeaker replays and their clean sources. Enrolment
    from three source clips of the speaker (a voiceprint recorded before the replay attack).
Attacks (targets = final speakers; references = `ref` clips only)
    toucan_search  held-out cloning family: for each targeted speaker, the Toucan GAN voice closest to
                   the references under Resemblyzer (a speaker model Kinvox does not use), 8 lines
    toucan         held-out, non-cloning GAN voices, IVR / everyday lines           (A2, F2 automation calls)
    overflow, neuralhmm  held-out neural-HMM + WaveGrad family, LJSpeech voice       (A2, F2)
    knnvc, freevc  seen-family controls on unseen speakers and domains              (A3)
    knnvc_rt       kNN-VC in 1 s chunks, real-time attacker                          (R1)
    challenge      toucan_search speaking issued challenge phrases                    (R2)
Channels: every attack clip under clean + 3 conditions, like the genuine trials.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

from ..registry import BACKEND
from .augment6 import conditions_for
from .gen6 import genuine, roles

DOCS = BACKEND.parent / "docs" / "eval" / "phase6"
PLAN = DOCS / "final_partition.json"
FINAL_CORPORA = ("crema_d", "ears")
N_TARGETS = 60             # speakers attacked by toucan_search / controls (30 per corpus)
LINES_PER_TARGET = 8
N_RT, N_CHALLENGE = 120, 120
N_NONCLONE_PER_FAMILY = 60
CONDITIONS_PER_CLIP = 4    # clean + 3


def _h(*a) -> str:
    return hashlib.sha256(":".join(map(str, a)).encode()).hexdigest()


def plan() -> dict:
    fin = [r for r in genuine("final") if r["corpus"] in FINAL_CORPORA]
    ro = roles(fin)
    speakers = sorted(ro)
    by_corpus = {c: sorted(s for s in speakers if s.startswith(c + ":")) for c in FINAL_CORPORA}
    targets = []
    for c in FINAL_CORPORA:
        targets += sorted(by_corpus[c], key=lambda s: _h("kinvox-p6-final-targets", s))[: N_TARGETS // 2]
    ctrl = sorted(targets, key=lambda s: _h("kinvox-p6-final-ctrl", s))
    rep = [r for r in genuine("replay-final") if r.get("kind") == "voices-source"]
    rro = roles(rep)
    out = {
        "corpora": list(FINAL_CORPORA), "speakers": {c: by_corpus[c] for c in FINAL_CORPORA},
        "roles": {s: {k: [r["clip_id"] for r in v] for k, v in ro[s].items()} for s in speakers},
        "trial_conditions": {r["clip_id"]: conditions_for(f"{r['clip_id']}:0", CONDITIONS_PER_CLIP) for s in speakers for r in ro[s]["trial"]},
        "attack_targets": {"toucan_search": targets, "knnvc": ctrl[: N_TARGETS // 2 + 10], "freevc": ctrl[N_TARGETS // 2 - 10:],
                           "knnvc_rt": ctrl, "challenge": targets},
        "attack_plan": {"toucan_search": LINES_PER_TARGET, "knnvc": LINES_PER_TARGET, "freevc": LINES_PER_TARGET,
                        "knnvc_rt": N_RT, "challenge": N_CHALLENGE, "toucan": N_NONCLONE_PER_FAMILY,
                        "overflow": N_NONCLONE_PER_FAMILY, "neuralhmm": N_NONCLONE_PER_FAMILY},
        "replay_final": {"speakers": sorted(rro), "enrol": {s: [r["clip_id"] for r in v["enrol"]] for s, v in rro.items()}},
        "calls": {"genuine": "EARS freeform (<= 60 s) per speaker; CREMA-D 12 sentences per speaker joined with 0.3-0.8 s pauses",
                  "clone": "toucan_search / knnvc lines of one target joined into one call",
                  "automation": "toucan / overflow / neuralhmm IVR, voicemail and accessibility lines, no identity claim"},
    }
    body = json.dumps(out, sort_keys=True)
    out["partition_sha256"] = hashlib.sha256(body.encode()).hexdigest()
    return out


if __name__ == "__main__":
    if sys.argv[1] == "plan":
        p = plan()
        DOCS.mkdir(parents=True, exist_ok=True)
        PLAN.write_text(json.dumps(p, indent=1))
        print(PLAN, p["partition_sha256"], {c: len(v) for c, v in p["speakers"].items()}, len(p["trial_conditions"]))
