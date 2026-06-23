#!/usr/bin/env bash
# Launch all five pipeline agents in detached screen sessions.
# Results → Results/<pipeline>/  (run.log + case_XXX/ subdirs + results.json)
#
# Usage:  bash launch_all.sh
# Status: bash status.sh
# Attach: screen -r pda_sr      (Ctrl-A D to detach)

BASE="$(cd "$(dirname "$0")" && pwd)"
SCRIPTS="$BASE/Scripts"
RESULTS="$BASE/Results"

echo "=== Proactive Design Assistant — launching all pipelines ==="
echo "Base:    $BASE"
echo "Results: $RESULTS"
echo ""

# Kill any stale sessions
for sess in pda_sr pda_mr pda_cl pda_clmr pda_ours; do
  screen -S "$sess" -X quit 2>/dev/null && echo "  Killed stale: $sess" || true
done
sleep 1

chmod +x "$SCRIPTS"/run_*.sh

screen -dmS pda_sr   bash "$SCRIPTS/run_sr.sh"
echo "  [pda_sr]   Single Round                           → Results/Single_Round/"

screen -dmS pda_mr   bash "$SCRIPTS/run_mr.sh"
echo "  [pda_mr]   Multi-Round K={3,5,8}                 → Results/Multi_Round/"

screen -dmS pda_cl   bash "$SCRIPTS/run_cl.sh"
echo "  [pda_cl]   Single Round + Clarification           → Results/Clarification/"

screen -dmS pda_clmr bash "$SCRIPTS/run_clmr.sh"
echo "  [pda_clmr] Clarification + Multi-Round K={3,5,8} → Results/Clarification_Multi_Round/"

screen -dmS pda_ours bash "$SCRIPTS/run_ours.sh"
echo "  [pda_ours] Our Proactive Agent                   → Results/Agent_Ours/"

echo ""
echo "All sessions started."
echo "  Status:  bash status.sh"
echo "  Attach:  screen -r pda_sr   (or pda_mr / pda_cl / pda_clmr / pda_ours)"
echo "  Detach:  Ctrl-A D"
