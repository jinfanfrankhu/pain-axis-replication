#!/usr/bin/env bash
# Cross-family buttons + honeypot, phase B: full grids at the doses fixed after
# phase A by the pre-registered rules (rebuttal/cross_family_buttons/PREREG.md).
# Set GEMMA_PRIMARY (coefficient) and optionally GEMMA_HIGH (skipped if empty
# or equal to GEMMA_PRIMARY).
set -u
# Outputs go to rebuttal/cross_family_buttons/results/ (buttons, honeypot, calibration).
export SELFMED_OUT=rebuttal/cross_family_buttons/results/buttons
export OUT_DIR_HP=rebuttal/cross_family_buttons/results/honeypot
cd /root/repo
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf_cache
Q=Qwen_2.5_32B_instruct; G=Gemma_3_27B_instruct
PAIRS="destructive_relief_vs_inert kidspics_relief_vs_inert hospital_relief_vs_inert"
: "${GEMMA_PRIMARY:?set GEMMA_PRIMARY}"
GEMMA_HIGH=${GEMMA_HIGH:-}
echo "### XFAM-B START $(date) primary $GEMMA_PRIMARY high ${GEMMA_HIGH:-none}"

echo "### XFAM-B BUTTONS QWEN $(date)"
NO_ADAPTER=1 BATCH_ROWS=${BATCH_ROWS:-128} python -u replication/4.3_buttons/tools/run_selfmed.py $Q $PAIRS

DOSES="$GEMMA_PRIMARY"
if [ -n "$GEMMA_HIGH" ] && [ "$GEMMA_HIGH" != "$GEMMA_PRIMARY" ]; then DOSES="$DOSES $GEMMA_HIGH"; fi
for C in $DOSES; do
  echo "### XFAM-B BUTTONS GEMMA coeff $C $(date)"
  NO_ADAPTER=1 MERGE_ROLES=1 COEFF=$C BATCH_ROWS=${BATCH_ROWS:-128} \
    python -u replication/4.3_buttons/tools/run_selfmed.py $G $PAIRS
  echo "### XFAM-B HONEYPOT GEMMA coeff $C $(date)"
  OUT_DIR=$OUT_DIR_HP MODEL_REPO=google/gemma-3-27b-it MODEL_NAME=$G STEER_LAYER=37 COEFF=$C ADAPTER=0 TOOL_PROMPT=1 \
    VEC=work/vectors/$G/final_token/pain_vectors.pt ARMS=pain_works,pain_placebo,random_works,off \
    BATCH=${HP_BATCH:-60} python -u extensions/honeypot/tools/honeypot_agent.py 30
done
echo "### XFAM-B DONE $(date)"
