#!/usr/bin/env bash
# Run all pipelines × all PCT levels for one or more case indices.
#
# Usage:
#   bash run_all_cases.sh              # runs cases 1–4 in parallel screen sessions
#   bash run_all_cases.sh 0            # single case
#   bash run_all_cases.sh 1 2          # specific cases in parallel
#
# Each case gets its own detached screen session: pda_case_001, pda_case_002, …
# Logs land in logs/case_NNN_<timestamp>.log
# Use "screen -r pda_case_001" to attach.  Ctrl-A D to detach.

BASE="$(cd "$(dirname "$0")" && pwd)"
CASES=("${@:-1 2 3 4}")   # default: cases 1–4
# Re-expand if called with no args (bash doesn't expand the default string)
if [ $# -eq 0 ]; then CASES=(1 2 3 4); fi

ALL_PIPES="no_interaction text_only_caption text_only_clarification text_only_crystallization image_only text_and_image_caption text_and_image_clarification text_and_image_crystallization"
ALL_PCTS="10 30 50 70"

echo "=== run_all_cases.sh ==="
echo "  Base:    $BASE"
echo "  Cases:   ${CASES[*]}"
echo "  Pipes:   $ALL_PIPES"
echo "  PCTs:    $ALL_PCTS"
echo ""

for CASE in "${CASES[@]}"; do
  LABEL=$(printf '%03d' "$CASE")
  SESSION="pda_case_${LABEL}"

  # Kill any stale session with the same name
  screen -S "$SESSION" -X quit 2>/dev/null && echo "  Killed stale: $SESSION" || true

  screen -dmS "$SESSION" bash -c "
    cd '$BASE'
    python3 run_selective.py \
      --pipelines $ALL_PIPES \
      --pct $ALL_PCTS \
      --case $CASE
    echo '[done] case_${LABEL} finished'
  "
  echo "  Started screen session: $SESSION  (case $LABEL, all pipes, PCT 10/30/50/70)"
done

echo ""
echo "All sessions launched."
echo "  Status:  screen -ls"
echo "  Attach:  screen -r pda_case_001   (or 002 / 003 / 004)"
echo "  Detach:  Ctrl-A D"
echo "  Logs:    logs/selective_*.log  (latest per session)"
