#!/usr/bin/env bash
# EXPLORATORY, not pre-registered: button task at the two L24 rungs below the
# pain-like threshold (r=0.06, 0.07), to see whether any Gemma dose leaves the
# task intact. Cannot change the verdict.
while pgrep -f "pilot_gemma.sh" > /dev/null; do sleep 15; done
cd /root/repo
mkdir -p rebuttal/cross_family_v3/results/buttons/exploratory
SELFMED_OUT=rebuttal/cross_family_v3/results/buttons/exploratory MODE=pilot SKIP_HONEYPOT=1 SPECS="Gemma_3_27B_instruct:24:0.2036 Gemma_3_27B_instruct:24:0.2375" bash rebuttal/cross_family_v3/jobs/pod_jobs_v3_run.sh
