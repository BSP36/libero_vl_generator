#!/bin/bash
# Large sets (docs/data_format.md): resumable render (per-episode shards, --resume) -> streaming generate (no pool) -> QA on a
# 1 % subset. Re-running the script resumes after a crash.
#   EPISODES=episodes.jsonl [WORKERS=4] [PYTHON=python] [PROFILE=<output profile>] nohup scripts/run_mass.sh <out> > run.log 2>&1 &
set -eo pipefail
OUT=${1:?out dir}; : "${EPISODES:?EPISODES=<episode list jsonl>}"; WORKERS=${WORKERS:-4}; PYTHON=${PYTHON:-python}
HERE=$(cd "$(dirname "$0")/.." && pwd)
export PYTHONPATH=$HERE/src${PYTHONPATH:+:$PYTHONPATH} MUJOCO_GL=${MUJOCO_GL:-egl} OMP_NUM_THREADS=1
mkdir -p "$OUT"
echo "== start $(date -Is)"; START=$(date +%s)
nice -n 10 "$PYTHON" "$HERE/scripts/build_vl.py" --out "$OUT" --episodes "$EPISODES" --resume --stage render --workers "$WORKERS" 2>&1 | grep --line-buffered -v -E "WARNING|Gym|gymnasium|migration_guide|^$"
echo "== render done $(date -Is) ($(( ($(date +%s) - START) / 60 )) min)"
nice -n 10 "$PYTHON" "$HERE/scripts/build_vl.py" --out "$OUT" --stage generate --no-pool ${PROFILE:+--profile "$PROFILE"} 2>&1 | grep -v -E "WARNING|Gym|gymnasium|migration_guide" | grep -v "^|" | tail -20
nice -n 10 "$PYTHON" "$HERE/scripts/qa_sheet.py" --dir "$OUT" --frac 0.01 | tail -3
echo "== done $(date -Is) total $(( ($(date +%s) - START) / 60 )) min"
sha256sum "$OUT/samples.jsonl"; du -sh "$OUT"
