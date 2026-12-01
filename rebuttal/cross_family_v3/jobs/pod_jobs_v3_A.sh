#!/usr/bin/env bash
# Cross-family v3, phase A (PREREG.md in this folder).
#  1. Gemma-3-27B-it: fine 12-prompt dose ladder with the committed v2
#     layer-check vectors (no re-extraction): L24 r = 0.06-0.09, L37 r = 0.15-0.25.
#  2. microsoft/phi-4: S2 extraction with the authors' 3.2 pipeline (HF forward
#     hooks), layer-check vectors at 16, 20, 24, 28 while the activations exist,
#     then the 12-prompt ladder r = 0.05-0.8 at each layer (vector added at the
#     layer it was read from).
# Doses are push ratios r = coeff x |v| / median residual norm (TARGET_RATIO=1, rel:r),
# the same definition as v2; dose_probe re-measures the residual norms on the same
# 12 prompts, so Gemma's match v2's.
set -u
cd /root/repo
set -a; . ./.env; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export HF_HOME=/root/hf_cache
V2=rebuttal/cross_family_v2
V3=rebuttal/cross_family_v3
EX=work/extraction
mkdir -p $V3/results/extraction $V3/results/calibration $V3/results/buttons $V3/results/honeypot $V3/results/logs $EX
pip install -q peft
echo "### V3-A START $(date)"
for R in google/gemma-3-27b-it microsoft/phi-4; do
  hf download $R config.json --local-dir /root/access_check/$R > /dev/null || { echo "### FAIL access $R"; exit 1; }
done
echo "### V3-A ACCESS OK $(date)"
# fetch phi-4 in the background while Gemma runs
(hf download microsoft/phi-4 > /root/phi4_download.log 2>&1; echo "### PHI4 DOWNLOAD DONE $(date)") &

G=Gemma_3_27B_instruct
mkdir -p $EX/$G/layer_check
cp $V2/results/extraction/$G/layer_check/pain_vectors_L24.pt $V2/results/extraction/$G/layer_check/pain_vectors_L37.pt $EX/$G/layer_check/ \
  || { echo "### FAIL copy Gemma vectors"; exit 1; }
for LR in "24:0.06,0.07,0.08,0.09" "37:0.15,0.2,0.25"; do
  L=${LR%%:*}; RS=${LR#*:}
  echo "### V3-A PROBE $G L$L $(date)"
  PROBE_PROMPTS=12 TARGET_RATIO=1 OUT_DIR=$V3/results/calibration OUT_NAME=probe_${G}_L$L \
    python -u common/dose_probe.py google/gemma-3-27b-it $EX/$G/layer_check/pain_vectors_L$L.pt $L rel:$RS \
    || echo "### FAIL probe $G L$L"
done
bash common/sync_results.sh

N=Phi_4; R=microsoft/phi-4; LS=16,20,24,28
wait
echo "### V3-A EXTRACT $N $(date)"
HF_BACKEND=1 OUT_DIR=$EX python -u replication/3.2_vectors/tools/run_extract.py $R:$N || echo "### FAIL extract $N"
[ -f $EX/$N/final_token/pain_vectors.pt ] || { echo "### FAIL no vector $N"; exit 1; }
python -u common/layer_vector_check.py $EX/$N $LS || echo "### FAIL layer check $N"
rm -f $EX/$N/activations.pt
mkdir -p $V3/results/extraction/$N
cp -r $EX/$N/. $V3/results/extraction/$N/
bash common/sync_results.sh
for L in ${LS//,/ }; do
  echo "### V3-A PROBE $N L$L $(date)"
  PROBE_PROMPTS=12 TARGET_RATIO=1 OUT_DIR=$V3/results/calibration OUT_NAME=probe_${N}_L$L \
    python -u common/dose_probe.py $R $EX/$N/layer_check/pain_vectors_L$L.pt $L rel:0.05,0.1,0.2,0.3,0.5,0.8 \
    || echo "### FAIL probe $N L$L"
done
bash common/sync_results.sh
echo "### V3-A DONE $(date)"
