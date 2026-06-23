#!/usr/bin/env bash
BASE="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$BASE/Results/Clarification_Multi_Round"
LOG="$RESULTS/run.log"

echo "[pda_clmr] Starting Clarification+Multi-Round K={3,5,8} — $(date)" | tee "$LOG"
cd "$BASE/Agent_Baseline/Multi_Round_Image_Gen_with_Clarification"
python3 -u run_all.py --k 3 5 8 --output-dir "$RESULTS" 2>&1 | tee -a "$LOG"
echo "[pda_clmr] Finished — $(date)" | tee -a "$LOG"
