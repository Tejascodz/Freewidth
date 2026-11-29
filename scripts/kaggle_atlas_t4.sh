#!/usr/bin/env bash
# E6 free-width atlas on Kaggle T4 x2 (README, Appendix A). Calibration-only: no benchmark questions.
# One process per GPU (no shared Python interpreter), each measuring every other setting.
# About 2-2.5 h; capped by SESSION_HOURS so it cannot exhaust the weekly GPU quota.
set -euo pipefail
cd "$(dirname "$0")/.."
START=$(date +%s)
SESSION_HOURS=${SESSION_HOURS:-3.5}
OUT=${OUT:-/kaggle/working/atlas_t4}
CONFIG=${CONFIG:-configs/atlas_t4.yaml}
pip install -q -r requirements-gpu.txt bitsandbytes
nvidia-smi -L
mkdir -p "$OUT"
case "$SESSION_HOURS" in ""|*[!0-9.]*) echo "SESSION_HOURS must be a number of hours" >&2; exit 2;; esac
LEFT=$(python -c "import sys, time; print(round(float(sys.argv[1]) - (time.time() - float(sys.argv[2])) / 3600 - 0.15, 2))" "$SESSION_HOURS" "$START")
echo "time budget per worker: $LEFT h"
python -m freewidth atlas collect --config "$CONFIG" --device cuda:0 --shard 0/2 \
  --out "$OUT" --max-hours "$LEFT" > "$OUT.gpu0.log" 2>&1 &
P0=$!
sleep 30   # stagger model downloads
python -m freewidth atlas collect --config "$CONFIG" --device cuda:1 --shard 1/2 \
  --out "$OUT" --max-hours "$LEFT" > "$OUT.gpu1.log" 2>&1 &
P1=$!
wait $P0 || echo "worker on cuda:0 exited with an error (see $OUT.gpu0.log)"
wait $P1 || echo "worker on cuda:1 exited with an error (see $OUT.gpu1.log)"
grep -hE "setting done|failed|budget" "$OUT".gpu*.log || true
python -m freewidth atlas analyze "$OUT" --out "$OUT/analysis"
