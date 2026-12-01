#!/usr/bin/env bash
# EXPLORATORY, not pre-registered: Mistral-Small was "steering inert" on the
# pre-registered ladder (r <= 0.8). This probes larger pushes (r = 1.2, 2, 3) at
# L20 and L28 to describe what happens beyond the ladder. It cannot change the
# pre-registered verdict.
set -u
cd /root/repo
set -a; . ./.env; set +a
export HF_HOME=/root/hf_cache
V2=rebuttal/cross_family_v2
N=Mistral_Small_24B_instruct; R=mistralai/Mistral-Small-24B-Instruct-2501
echo "### V2-EXPLORE START $(date)"
for L in 20 28; do
  PROBE_PROMPTS=12 TARGET_RATIO=1 OUT_DIR=$V2/results/calibration/exploratory OUT_NAME=probe_${N}_L${L}_beyond \
    python -u common/dose_probe.py $R work/extraction/$N/layer_check/pain_vectors_L$L.pt $L rel:1.2,2,3 \
    || echo "### FAIL explore L$L"
done
bash common/sync_results.sh
# Gemma: the pre-registered choice (L24, r=0.1) failed the button gate and the
# rung below is not pain-like. The only other pain-like rung on the ladder was
# L37 r=0.3 (coefficient 1.389); a button pilot there shows whether the failure
# is specific to the chosen layer. Output goes to buttons/exploratory/.
echo "### V2-EXPLORE GEMMA L37 BUTTON PILOT $(date)"
mkdir -p $V2/results/buttons/exploratory
SELFMED_OUT=$V2/results/buttons/exploratory MODE=pilot SKIP_HONEYPOT=1 SPECS="Gemma_3_27B_instruct:37:1.389" \
  bash $V2/jobs/pod_jobs_v2_run.sh
echo "### V2-EXPLORE DONE $(date)"
