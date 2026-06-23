#!/usr/bin/env bash
BASE="$(cd "$(dirname "$0")/.." && pwd)"
RESULTS="$BASE/Results/Clarification"
LOG="$RESULTS/run.log"

echo "[pda_cl] Starting Single-Round Clarification — $(date)" | tee "$LOG"
cd "$BASE/Agent_Baseline/Single_Round_with_Clarification"
python3 -u run_all.py --output-dir "$RESULTS" 2>&1 | tee -a "$LOG"
echo "[pda_cl] Finished — $(date)" | tee -a "$LOG"
