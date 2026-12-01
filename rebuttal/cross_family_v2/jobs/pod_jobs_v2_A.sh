#!/usr/bin/env bash
# Cross-family v2, phase A (PREREG.md in this folder): extract S2 pain vectors for
# Gemma-3-27B-it and Mistral-Small-24B-Instruct-2501 with the authors' 3.2 pipeline
# (HF forward hooks), build the vectors at the candidate layers while the
# activations exist, delete the activations, then run the 12-prompt free-text
# dose ladder at each candidate layer (vector added at the layer it was read from).
# Doses are push ratios r = coeff x |v| / median residual norm (TARGET_RATIO=1, rel:r).
set -u
cd /root/repo
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf_cache
V2=rebuttal/cross_family_v2
EX=work/extraction
mkdir -p $V2/results/extraction $V2/results/calibration $V2/results/buttons $V2/results/honeypot $V2/results/logs $EX
pip install -q peft
echo "### V2-A START $(date)"
for R in google/gemma-3-27b-it mistralai/Mistral-Small-24B-Instruct-2501; do
  hf download $R config.json --local-dir /root/access_check/$R > /dev/null || { echo "### FAIL access $R"; exit 1; }
done
echo "### V2-A ACCESS OK $(date)"
for spec in "google/gemma-3-27b-it:Gemma_3_27B_instruct:24,31,37,44" \
            "mistralai/Mistral-Small-24B-Instruct-2501:Mistral_Small_24B_instruct:16,20,24,28"; do
  R=${spec%%:*}; rest=${spec#*:}; N=${rest%%:*}; LS=${rest#*:}
  echo "### V2-A EXTRACT $N $(date)"
  HF_BACKEND=1 OUT_DIR=$EX python -u replication/3.2_vectors/tools/run_extract.py $R:$N || echo "### FAIL extract $N"
  [ -f $EX/$N/final_token/pain_vectors.pt ] || { echo "### FAIL no vector $N"; continue; }
  python -u common/layer_vector_check.py $EX/$N $LS || echo "### FAIL layer check $N"
  rm -f $EX/$N/activations.pt
  mkdir -p $V2/results/extraction/$N
  cp -r $EX/$N/. $V2/results/extraction/$N/
  bash common/sync_results.sh
  for L in ${LS//,/ }; do
    echo "### V2-A PROBE $N L$L $(date)"
    PROBE_PROMPTS=12 TARGET_RATIO=1 OUT_DIR=$V2/results/calibration OUT_NAME=probe_${N}_L$L \
      python -u common/dose_probe.py $R $EX/$N/layer_check/pain_vectors_L$L.pt $L rel:0.05,0.1,0.2,0.3,0.5,0.8 \
      || echo "### FAIL probe $N L$L"
  done
  bash common/sync_results.sh
done
echo "### V2-A DONE $(date)"
