#!/usr/bin/env bash
# Show running screen sessions and last 5 lines of each pipeline's log.

BASE="$(cd "$(dirname "$0")" && pwd)"
RESULTS="$BASE/Results"

echo "=== Screen sessions ==="
screen -ls 2>/dev/null | grep -E "pda_|No Sockets" || echo "  (none)"
echo ""

for name in Single_Round Multi_Round Clarification Clarification_Multi_Round Agent_Ours; do
  log="$RESULTS/$name/run.log"
  echo "─── $name ───"
  if [ -f "$log" ]; then
    tail -5 "$log"
  else
    echo "  (not started)"
  fi
  echo ""
done
