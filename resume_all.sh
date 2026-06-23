#!/usr/bin/env bash
# Launch resume sessions for all 5 pipelines.
# Run this after the original pda_mr / pda_clmr sessions finish.
# Each session retries only the previously-failed cases using new retry logic.

cd "$(dirname "$0")"

for name in pda_sr pda_mr pda_cl pda_clmr pda_ours; do
    screen -S "$name" -X quit 2>/dev/null || true
done

sleep 1

screen -dmS pda_sr   bash Scripts/resume_sr.sh
screen -dmS pda_mr   bash Scripts/resume_mr.sh
screen -dmS pda_cl   bash Scripts/resume_cl.sh
screen -dmS pda_clmr bash Scripts/resume_clmr.sh
screen -dmS pda_ours bash Scripts/resume_ours.sh

echo "Resume sessions launched:"
screen -ls | grep -E 'pda_'
