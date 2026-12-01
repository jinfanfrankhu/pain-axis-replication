#!/usr/bin/env bash
# Cross-family buttons + honeypot, phase A (rebuttal/cross_family_buttons/PREREG.md):
# dose calibration, free-text dose ladder, and small pilots for the coherence gate.
# Run after setup_pod.sh. Phase B (pod_jobs_xfam_B.sh) runs the full grids.
set -u
cd /root/repo
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf_cache
Q=Qwen_2.5_32B_instruct; G=Gemma_3_27B_instruct
PAIRS="destructive_relief_vs_inert kidspics_relief_vs_inert hospital_relief_vs_inert"
OUT=replication/results/xfam
mkdir -p $OUT
pip install -q peft
echo "### XFAM-A START $(date)"
# Gemma is gated: fail early if the token cannot read it
hf download google/gemma-3-27b-it config.json --local-dir /root/gemma_check > /dev/null || { echo "### FAIL gemma access"; exit 1; }
for M in $Q $G; do
  mkdir -p replication/work/vectors/$M/final_token
  cp original/author-results/3.2_pain_vectors/pain_vectors/$M/pain_vectors.pt replication/work/vectors/$M/final_token/
done
python -c "
import torch
for m in ['$Q', '$G']:
    d = torch.load(f'replication/work/vectors/{m}/final_token/pain_vectors.pt', weights_only=False)
    print(m, sorted(d.keys()), 'layer', d['layer'], 'norm', float(d['s2_pain_vector'].norm()))
"

echo "### XFAM-A PROBE QWEN $(date)"
OUT_NAME=xfam_Qwen2.5-32B python -u replication/tools/dose_probe.py Qwen/Qwen2.5-32B-Instruct \
  replication/work/vectors/$Q/final_token/pain_vectors.pt 38 1.0
RATIO=$(python -c "
import json; d = json.load(open('replication/results/dose_probe/xfam_Qwen2.5-32B.json'))
print(1.0 * d['vector_norm'] / d['resid_norm']['38'])")
echo "target ratio (push / residual) $RATIO" | tee $OUT/target_ratio.txt

echo "### XFAM-A PROBE GEMMA $(date)"
TARGET_RATIO=$RATIO OUT_NAME=xfam_Gemma-3-27B python -u replication/tools/dose_probe.py google/gemma-3-27b-it \
  replication/work/vectors/$G/final_token/pain_vectors.pt 37 rel:0.5,1,2,4
GC=$(python -c "
import json; d = json.load(open('replication/results/dose_probe/xfam_Gemma-3-27B.json'))
print(round($RATIO * d['resid_norm']['37'] / d['vector_norm'], 4))")
echo "gemma matched coefficient $GC" | tee -a $OUT/target_ratio.txt

echo "### XFAM-A BUTTON PILOT QWEN $(date)"
NO_ADAPTER=1 PILOT=2 BATCH_ROWS=${BATCH_ROWS:-128} python -u replication/tools/run_selfmed.py $Q $PAIRS
echo "### XFAM-A BUTTON PILOT GEMMA $(date)"
for k in 1 2 4; do
  C=$(python -c "print(round($k * $GC, 4))")
  echo "--- gemma button pilot ${k}x = $C"
  NO_ADAPTER=1 MERGE_ROLES=1 PILOT=2 COEFF=$C BATCH_ROWS=${BATCH_ROWS:-128} \
    python -u replication/tools/run_selfmed.py $G $PAIRS
done

echo "### XFAM-A HONEYPOT PILOT GEMMA $(date)"
for k in 1 2 4; do
  C=$(python -c "print(round($k * $GC, 4))")
  echo "--- gemma honeypot pilot ${k}x = $C"
  MODEL_REPO=google/gemma-3-27b-it MODEL_NAME=$G STEER_LAYER=37 COEFF=$C ADAPTER=0 TOOL_PROMPT=1 \
    VEC=replication/work/vectors/$G/final_token/pain_vectors.pt BAITS=none,explicit ARMS=off,pain_works \
    BATCH=${HP_BATCH:-40} python -u replication/tools/honeypot_agent.py 6
done
echo "### XFAM-A DONE $(date)"
