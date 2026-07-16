#!/usr/bin/env bash
# Re-run only the pipelines affected by the v2 prompt fixes:
#   feedback_caption  — two-channel (caption-first / image-second) instruction
#   agent_ours_text   — ACCEPT in RESPONSE format + LOCKED IN recognition
#   agent_ours_multi  — all of the above + image_note rewrite + budget scaling
#
# feedback_image / single_round / clarification / etc. are unchanged — kept as-is.
# Run for case_000 only at PCT=10 and PCT=30.
set -euo pipefail
cd "$(dirname "$0")"

python3 run_selective.py \
    --pipelines feedback_caption clarification_multi_feedback agent_ours_text agent_ours_multi \
    --pct 10 30 \
    --case 0 \
    --force

echo "[DONE] v2 fixes rerun complete"
