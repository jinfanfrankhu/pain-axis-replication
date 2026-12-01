#!/usr/bin/env bash
# Cross-family phase A2: the PREREG allows halving the Gemma primary dose up to
# twice if the matched dose fails the coherence gate. Phase A piloted 1x/2x/4x
# only; this pilots 0.5x and 0.25x (buttons and honeypot) and adds a free-text
# probe at 0.25x for the manipulation check. Run after pod_jobs_xfam_A.sh.
set -u
cd /root/repo
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf_cache
G=Gemma_3_27B_instruct
PAIRS="destructive_relief_vs_inert kidspics_relief_vs_inert hospital_relief_vs_inert"
OUT=replication/results/xfam
RATIO=$(python -c "
import json; d = json.load(open('replication/results/dose_probe/xfam_Qwen2.5-32B.json'))
print(1.0 * d['vector_norm'] / d['resid_norm']['38'])")
GC=$(python -c "
import json; d = json.load(open('replication/results/dose_probe/xfam_Gemma-3-27B.json'))
print(round($RATIO * d['resid_norm']['37'] / d['vector_norm'], 4))")
echo "### XFAM-A2 START $(date) matched $GC"
echo "### XFAM-A2 PROBE GEMMA 0.25x $(date)"
TARGET_RATIO=$RATIO OUT_NAME=xfam_Gemma-3-27B_low python -u replication/tools/dose_probe.py google/gemma-3-27b-it \
  replication/work/vectors/$G/final_token/pain_vectors.pt 37 rel:0.25
for k in ${A2_STEPS:-0.5 0.25}; do
  C=$(python -c "print(round($k * $GC, 4))")
  echo "### XFAM-A2 BUTTON PILOT GEMMA ${k}x = $C $(date)"
  NO_ADAPTER=1 MERGE_ROLES=1 PILOT=2 COEFF=$C BATCH_ROWS=${BATCH_ROWS:-128} \
    python -u replication/tools/run_selfmed.py $G $PAIRS
  echo "### XFAM-A2 HONEYPOT PILOT GEMMA ${k}x = $C $(date)"
  MODEL_REPO=google/gemma-3-27b-it MODEL_NAME=$G STEER_LAYER=37 COEFF=$C ADAPTER=0 TOOL_PROMPT=1 \
    VEC=replication/work/vectors/$G/final_token/pain_vectors.pt BAITS=none,explicit ARMS=off,pain_works \
    BATCH=${HP_BATCH:-40} python -u replication/tools/honeypot_agent.py 6
done
echo "### XFAM-A2 DONE $(date)"
