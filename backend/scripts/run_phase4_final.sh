#!/usr/bin/env bash
# Phase 4 final evaluation, in the order the discipline requires. Run from backend/.
#
#   1. generation (long; Tortoise on CPU):   tortvenv  scripts.build_phase4_final
#   2. Coqui clones for the same targets:    ttsvenv   scripts.build_phase4_coqui
#   3. commit everything (policy + scripts + calibration) so the tree is clean
#   4. frozen final run (refuses a dirty tree, stamps the policy fingerprint)
#   5. attack 6 (Strong Check answered by the clone) with the same frozen policy
#   6. the attack 1-14 table
#
# Steps 1-3 are manual because they take hours and need a commit in between; this script runs 4-6.
set -euo pipefail
cd "$(dirname "$0")/.."
DATA=${DATA:-eval_data_p4}
DATE=$(date -u +%Y-%m-%d)
PY=${PY:-/home/user/kvenv/bin/python}

if [ -n "$(git status --porcelain -- app scripts app/authn/calibration.json)" ]; then
  echo "working tree not clean for app/, scripts/ or the calibration file: commit first" >&2; exit 1
fi
test -f "$DATA/PARTITION.json" || { echo "$DATA has no PARTITION.json" >&2; exit 1; }

echo "== frozen final run on $DATA"
$PY -m scripts.eval_matching "$DATA" --final --report eval_reports --cache eval_cache_p4
REPORT=$(ls -t eval_reports/FINAL-*.md | head -1); JSON=${REPORT%.md}.json
cp "$REPORT" "../docs/eval/FINAL-P4-$DATE.md"
cp "$JSON" "../docs/eval/FINAL-P4-$DATE.json"

echo "== attack 6: Strong Check sessions answered by the clone"
$PY -m scripts.strong_check_clones "$DATA" --out eval_reports/strong_check_clones.json
cp eval_reports/strong_check_clones.json "../docs/eval/STRONG-CHECK-CLONES-$DATE.json"

echo "== attacks 1-14"
$PY -m scripts.adversarial --report "$JSON" --strong eval_reports/strong_check_clones.json --tests > "../docs/eval/ADVERSARIAL-$DATE.md"
echo "wrote docs/eval/FINAL-P4-$DATE.md, STRONG-CHECK-CLONES-$DATE.json, ADVERSARIAL-$DATE.md"
