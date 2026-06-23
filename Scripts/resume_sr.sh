#!/usr/bin/env bash
BASE="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$BASE/Results/Single_Round"
LOG="$RESULTS/run.log"

echo "[pda_sr] Resuming Single Round — $(date)" | tee -a "$LOG"
cd "$BASE/Agent_Baseline/Single_Round_Image_Gen"
python3 -u run_all.py --output-dir "$RESULTS" --resume 2>&1 | tee -a "$LOG"
echo "[pda_sr] Resume finished — $(date)" | tee -a "$LOG"
