#!/usr/bin/env bash
while pgrep -f "pod_jobs_v3_A.sh" > /dev/null; do sleep 15; done
cd /root/repo
MODE=pilot SPECS="Gemma_3_27B_instruct:24:0.2714 Gemma_3_27B_instruct:24:0.3053" bash rebuttal/cross_family_v3/jobs/pod_jobs_v3_run.sh
