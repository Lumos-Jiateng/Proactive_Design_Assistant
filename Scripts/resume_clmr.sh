#!/usr/bin/env bash
BASE="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$BASE/Results/Clarification_Multi_Round"
LOG="$RESULTS/run.log"

echo "[pda_clmr] Resuming Clarification+Multi Round — $(date)" | tee -a "$LOG"
cd "$BASE/Agent_Baseline/Multi_Round_Image_Gen_with_Clarification"
python3 -u run_all.py --output-dir "$RESULTS" --resume 2>&1 | tee -a "$LOG"
echo "[pda_clmr] Resume finished — $(date)" | tee -a "$LOG"
