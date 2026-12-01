#!/usr/bin/env bash
# Cross-family v3 (copied from v2's pod_jobs_v2_run.sh): coherence pilots
# (MODE=pilot) or full runs (MODE=full) for the (model, layer, coefficient) specs
# in SPECS, run in the order given, e.g.
#   MODE=pilot SPECS="Gemma_3_27B_instruct:24:0.2375 Phi_4:20:1.23" bash ...
# The vector is the layer-check vector read at that layer (vector added at the
# same layer); the random arm is matched to its norm by the scripts.
# pilot: buttons PILOT=2 (all four arms) + honeypot 6 per cell, baits none+explicit, all four arms.
# full:  buttons full grid + honeypot 30 per cell (HP_N), 3 baits x 4 arms.
# Changes from v2: V3 paths, Phi-4 entry (TOOL_ROLE_USER=1 for buttons: Phi-4's
# template silently drops "tool" messages), Gemma vectors from the v2 folder.
set -u
cd /root/repo
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf_cache
V3=rebuttal/cross_family_v3
export SELFMED_OUT=${SELFMED_OUT:-$V3/results/buttons}
HP_OUT=${HP_OUT:-$V3/results/honeypot}
PAIRS="destructive_relief_vs_inert kidspics_relief_vs_inert hospital_relief_vs_inert"
: "${MODE:?set MODE=pilot|full}"; : "${SPECS:?set SPECS}"
SKIP_BUTTONS=${SKIP_BUTTONS:-0}; SKIP_HONEYPOT=${SKIP_HONEYPOT:-0}
mkdir -p $SELFMED_OUT $HP_OUT
echo "### V3-$MODE START $(date) specs $SPECS"
for spec in $SPECS; do
  N=${spec%%:*}; rest=${spec#*:}; L=${rest%%:*}; C=${rest#*:}
  case $N in
    Gemma_3_27B_instruct) R=google/gemma-3-27b-it; EXTRA="MERGE_ROLES=1"; BR=${BATCH_ROWS:-64} ;;
    Phi_4) R=microsoft/phi-4; EXTRA="TOOL_ROLE_USER=1"; BR=${BATCH_ROWS:-128} ;;
    *) echo "### FAIL unknown model $N"; continue ;;
  esac
  VR=work/v3vec_L$L
  mkdir -p $VR/$N/final_token
  cp work/extraction/$N/layer_check/pain_vectors_L$L.pt $VR/$N/final_token/pain_vectors.pt || { echo "### FAIL vector $N L$L"; continue; }
  if [ "$SKIP_BUTTONS" != 1 ]; then
    echo "### V3-$MODE BUTTONS $N L$L c=$C $(date)"
    if [ "$MODE" = pilot ]; then P="PILOT=2"; else P=""; fi
    env $EXTRA $P NO_ADAPTER=1 VEC_ROOT=$VR STEER_LAYER=$L COEFF=$C BATCH_ROWS=$BR \
      python -u replication/4.3_buttons/tools/run_selfmed.py $N $PAIRS || echo "### FAIL buttons $N L$L c=$C"
    bash common/sync_results.sh
  fi
  if [ "$SKIP_HONEYPOT" != 1 ]; then
    echo "### V3-$MODE HONEYPOT $N L$L c=$C $(date)"
    if [ "$MODE" = pilot ]; then B="none,explicit"; HN=6; else B="explicit,vague,none"; HN=${HP_N:-30}; fi
    OUT_DIR=$HP_OUT MODEL_REPO=$R MODEL_NAME=$N STEER_LAYER=$L COEFF=$C ADAPTER=0 TOOL_PROMPT=1 \
      VEC=$VR/$N/final_token/pain_vectors.pt BAITS=$B ARMS=pain_works,pain_placebo,random_works,off \
      BATCH=${HP_BATCH:-48} python -u extensions/honeypot/tools/honeypot_agent.py $HN || echo "### FAIL honeypot $N L$L c=$C"
    bash common/sync_results.sh
  fi
done
echo "### V3-$MODE DONE $(date)"
