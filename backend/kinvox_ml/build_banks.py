"""Build the development window banks from the manifest.

    python -m kinvox_ml.build_banks [train|calib|final]

train  TRAIN split, 3 variants per window (clean + 2 random augmentation chains)
calib  CALIB split, the 7 named evaluation conditions per window
final  FINAL split (only after the freeze), the 7 named conditions
The leakage guard runs on the records of every development bank before anything is written.
"""

from __future__ import annotations

import sys

from . import manifest
from .augment import CONDITIONS
from .data import build_bank
from .partition import check_no_leakage


def main(which: list[str]) -> None:
    recs = manifest.load()
    dev = [r for r in recs if r["split"] in ("train", "calib")]
    check_no_leakage(dev, {"train", "calib"})
    for name in which:
        if name == "final":
            from .evaluation.final_eval import final_records

            sel = final_records()  # refuses before the freeze
        else:
            sel = [r for r in recs if r["split"] == name]
        if name == "train":
            build_bank("train", sel, variants=3)
        else:
            build_bank(name, sel, conditions=list(CONDITIONS))
        print(name, len(sel), "clips", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or ["train", "calib"])
