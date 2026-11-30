#!/usr/bin/env bash
# Full rebuild after code or data changes: Phase 1 + splits, Phase 2 LM and embeddings,
# both zips (rebuild_all.sh), then Phase 3 neural LMs, NER baselines and the models zip again.
# Run detached:  setsid nohup bash scripts/rerun_all.sh > rerun_all.log 2>&1 < /dev/null &
# Ends with rerun_all.done, or rerun_all.failed naming the failed line.
# Stop the demo first: it holds several GB of models, and the rebuild needs the memory.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHON="${PYTHON:-.venv-phase2/bin/python}"
rm -f rerun_all.done rerun_all.failed
trap 'echo "failed at line $LINENO" > rerun_all.failed' ERR

stamp() { echo "== $(date +%T) $*"; }
stamp "rebuild_all (Phase 1, Phase 2 LM + embeddings, zips)"
bash scripts/rebuild_all.sh
stamp "Phase 3 neural LMs"
bash scripts/run_phase3_lm.sh
stamp "NER baselines"
"$PYTHON" scripts/phase3/ner_baselines.py
# Demo caches come from train.txt; delete them so the demo rebuilds them from the new splits.
rm -f data/models/demo_ngram.npz data/models/demo_piece_counts.npy
stamp "models zip (now with the new Phase 3 checkpoints)"
MZIP=../konkani_models.zip
rm -f "$MZIP"
zip -qr1 "$MZIP" data/models -x 'data/models/lc/*' 'data/models/train.tok.txt' 'data/models/demo_ngram.npz' 'data/models/timings*'
stamp "done"
touch rerun_all.done
