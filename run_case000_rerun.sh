#!/usr/bin/env bash
# Re-run all pipelines for case_000 at PCT=10 and PCT=30 with force-wipe.
# Launched by Claude Code; log tailed via: tail -f logs/selective_case000_*.log
set -euo pipefail
cd "$(dirname "$0")"

python3 run_selective.py \
    --pipelines single_round clarification feedback_caption feedback_image \
                clarification_multi_feedback multi_clarification \
                agent_ours_text agent_ours_multi \
    --pct 10 30 \
    --case 0 \
    --force

echo "[DONE] case_000 rerun complete"
