"""Three-way speaker partition, fixed by hash so it never depends on results.

  train   reserved for model development (fine-tuning, feature work). Unused so far.
  calib   threshold and policy development. The only fold scripts/eval_matching.py
          may derive calibration from.
  final   frozen held-out evaluation. Results on it are only valid for the policy
          commit recorded in calibration.json["frozen"]; see docs/SECURITY_BAR.md.

Speakers with hand-collected attack audio ("dt") are pinned to `final`.
"""

import hashlib

PINNED = {"dt": "final"}
SPLIT = (("train", 0.2), ("calib", 0.4), ("final", 0.4))


def partition_of(speaker: str) -> str:
    if speaker in PINNED:
        return PINNED[speaker]
    h = int.from_bytes(hashlib.sha256(f"kinvox-partition-v1:{speaker}".encode()).digest()[:4], "big") / 2**32
    acc = 0.0
    for name, share in SPLIT:
        acc += share
        if h < acc:
            return name
    return SPLIT[-1][0]
