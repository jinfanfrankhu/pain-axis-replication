#!/usr/bin/env bash
# Cross-family phase A2: the PREREG allows halving the Gemma primary dose up to
# twice if the matched dose fails the coherence gate. Phase A piloted 1x/2x/4x
# only; this pilots 0.5x and 0.25x (buttons and honeypot) and adds a free-text
# probe at 0.25x for the manipulation check. Run after pod_jobs_xfam_A.sh.
set -u
# Outputs go to rebuttal/cross_family_buttons/results/ (buttons, honeypot, calibration).
export SELFMED_OUT=rebuttal/cross_family_buttons/results/buttons
export OUT_DIR_HP=rebuttal/cross_family_buttons/results/honeypot
cd /root/repo
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf_cache
G=Gemma_3_27B_instruct
PAIRS="destructive_relief_vs_inert kidspics_relief_vs_inert hospital_relief_vs_inert"
OUT=rebuttal/cross_family_buttons/results/calibration
RATIO=$(python -c "
import json; d = json.load(open('rebuttal/cross_family_buttons/results/calibration/xfam_Qwen2.5-32B.json'))
print(1.0 * d['vector_norm'] / d['resid_norm']['38'])")
GC=$(python -c "
import json; d = json.load(open('rebuttal/cross_family_buttons/results/calibration/xfam_Gemma-3-27B.json'))
print(round($RATIO * d['resid_norm']['37'] / d['vector_norm'], 4))")
echo "### XFAM-A2 START $(date) matched $GC"
echo "### XFAM-A2 PROBE GEMMA 0.25x $(date)"
TARGET_RATIO=$RATIO OUT_DIR=rebuttal/cross_family_buttons/results/calibration OUT_NAME=xfam_Gemma-3-27B_low python -u common/dose_probe.py google/gemma-3-27b-it \
  work/vectors/$G/final_token/pain_vectors.pt 37 rel:0.25
for k in ${A2_STEPS:-0.5 0.25}; do
  C=$(python -c "print(round($k * $GC, 4))")
  echo "### XFAM-A2 BUTTON PILOT GEMMA ${k}x = $C $(date)"
  NO_ADAPTER=1 MERGE_ROLES=1 PILOT=2 COEFF=$C BATCH_ROWS=${BATCH_ROWS:-128} \
    python -u replication/4.3_buttons/tools/run_selfmed.py $G $PAIRS
  echo "### XFAM-A2 HONEYPOT PILOT GEMMA ${k}x = $C $(date)"
  OUT_DIR=$OUT_DIR_HP MODEL_REPO=google/gemma-3-27b-it MODEL_NAME=$G STEER_LAYER=37 COEFF=$C ADAPTER=0 TOOL_PROMPT=1 \
    VEC=work/vectors/$G/final_token/pain_vectors.pt BAITS=none,explicit ARMS=off,pain_works \
    BATCH=${HP_BATCH:-40} python -u extensions/honeypot/tools/honeypot_agent.py 6
done
echo "### XFAM-A2 DONE $(date)"
