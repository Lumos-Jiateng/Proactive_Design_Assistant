#!/usr/bin/env bash
BASE="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$BASE/Results/Multi_Round"
LOG="$RESULTS/run.log"

echo "[pda_mr] Starting Multi-Round K={3,5,8} — $(date)" | tee "$LOG"
cd "$BASE/Agent_Baseline/Multiple_Round_Image_Gen"
python3 -u run_all.py --k 3 5 8 --output-dir "$RESULTS" 2>&1 | tee -a "$LOG"
echo "[pda_mr] Finished — $(date)" | tee -a "$LOG"
