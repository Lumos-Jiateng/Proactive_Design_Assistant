#!/bin/bash
# Launch run_testing_eval.py in a detached screen session.
# Usage:
#   ./Scripts/run_testing.sh              # all 4 explicit% levels
#   ./Scripts/run_testing.sh --pct 10 30  # specific levels
#   ./Scripts/run_testing.sh --eval-only  # skip generation, re-run eval

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/testing_eval_$(date +%Y%m%d_%H%M%S).log"

SESSION="testing_eval"
screen -S "$SESSION" -X quit 2>/dev/null || true

screen -dmS "$SESSION" bash -c "
  cd '$ROOT'
  set -a
  source Agent_Baseline/Single_Round_Image_Gen/.env
  set +a
  python3 -u run_testing_eval.py $@ 2>&1 | tee '$LOG'
  echo '[SESSION DONE] exit \$?'
"

echo "Screen '$SESSION' started."
echo "Log:    tail -f $LOG"
echo "Attach: screen -r $SESSION"
