"""Add impostor-only speakers to the Phase 4 final tree: the never-enrolled speakers beyond the
first N targets in scripts/phase4_final_speakers.json contribute one genuine utterance each
(category B against every target voiceprint), so R3 reaches its 2,000-pair minimum. They get
no enrolment and no clones. PARTITION.json pins them to "final".

    python -m scripts.add_phase4_impostors eval_data eval_data_p4 --targets 32
"""

import argparse
import json
import shutil
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path)
ap.add_argument("dst", type=Path)
ap.add_argument("--targets", type=int, default=32)
args = ap.parse_args()
sel = json.loads((Path(__file__).parent / "phase4_final_speakers.json").read_text())["speakers"]
part_path = args.dst / "PARTITION.json"
partition = json.loads(part_path.read_text()) if part_path.exists() else {}
n = 0
for s in sel[args.targets:]:
    d = args.dst / "speakers" / s["speaker"] / "bonafide"
    partition[s["speaker"]] = "final"  # always (re)pinned: the tree builders may rewrite PARTITION.json
    if (d / Path(s["file"]).name).exists():
        continue
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(args.src / s["file"], d / Path(s["file"]).name)
    n += 1
part_path.write_text(json.dumps(partition, indent=1, sort_keys=True))
print(f"added {n} impostor-only speakers; PARTITION.json now pins {len(partition)} speakers")
