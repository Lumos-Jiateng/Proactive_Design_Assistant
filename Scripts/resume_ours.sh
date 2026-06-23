#!/usr/bin/env bash
BASE="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$BASE/Results/Agent_Ours"
LOG="$RESULTS/run.log"

echo "[pda_ours] Resuming Agent_Ours — $(date)" | tee -a "$LOG"
cd "$BASE/Agent_Ours"
python3 -u run_all.py --output-dir "$RESULTS" --resume 2>&1 | tee -a "$LOG"
echo "[pda_ours] Resume finished — $(date)" | tee -a "$LOG"
