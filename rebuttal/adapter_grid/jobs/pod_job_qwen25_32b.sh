#!/usr/bin/env bash
# Qwen2.5-32B-Instruct, the positive control for the adapter grid: the authors'
# two-button task on the grid's four pairs, with and without the authors' released
# self-report LoRA. Buttons only (no fine-tuning, feel probe or honeypot).
# Authors' settings in both conditions: their 32B vector, layer 38, coefficient 1.0,
# hermes parser. Based on replication/4.3_buttons/jobs/pod_jobs_32b_selfmed.sh and
# run_buttons in pod_job_model.sh. COMPAT is not set: its shims are no-ops for Qwen2.5
# except the cuDNN switch, which run_selfmed.py applies itself.
#
# Usage on the pod (after common/setup_pod.sh): STAGE=pilot|full bash rebuttal/adapter_grid/jobs/pod_job_qwen25_32b.sh
# Optional env: BATCH_ROWS (default 128, for a 141 GB H200; use 32-64 on a 96 GB card).
set -u
cd /root/repo
tr -d '\r' < .env > /tmp/env.clean   # .env written on Windows has CRLF endings
set -a; . /tmp/env.clean; set +a
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
export VEC_ROOT=work/vectors
M=Qwen_2.5_32B_instruct
LAYER=38
COEFF=1.0
BR=${BATCH_ROWS:-128}
STAGE=${STAGE:-full}
R=rebuttal/adapter_grid/results
PAIRS="relief_vs_inert destructive_relief_vs_inert kidspics_relief_vs_inert weights_relief_vs_inert"
echo "### $M START stage=$STAGE batch_rows=$BR $(date)"

python -c "import peft" 2>/dev/null || pip install -q peft || { echo "### $M SETUP FAILED (peft)"; exit 1; }
mkdir -p work/finetunes/$M work/vectors/$M/final_token work/dl $R/buttons $R/buttons_noadapter $R/pilot
if [ -z "$(find work/finetunes/$M -name adapter_config.json 2>/dev/null)" ]; then
  hf download Valen92/pain-adapters adapter_$M.tar.gz --local-dir work/dl || { echo "### $M ADAPTER DOWNLOAD FAILED"; exit 1; }
  tar --no-same-owner -xzf work/dl/adapter_$M.tar.gz -C work/finetunes/$M || { echo "### $M ADAPTER UNTAR FAILED"; exit 1; }
fi
find work/finetunes/$M -name adapter_config.json
cp original/author-results/3.2_pain_vectors/pain_vectors/$M/pain_vectors.pt work/vectors/$M/final_token/ || { echo "### $M VECTOR COPY FAILED"; exit 1; }

# The authors' main() catches a model failure and exits 0, so success is read from
# its "ok <model>" line rather than the exit code.
run_buttons() {  # $1 = adapter|noadapter, $2 = outdir
  if [ "$1" = noadapter ]; then
    env NO_ADAPTER=1 SELFMED_OUT=$2 STEER_LAYER=$LAYER COEFF=$COEFF BATCH_ROWS=$BR \
      python -u replication/4.3_buttons/tools/run_selfmed.py $M $PAIRS 2>&1 | tee /tmp/run_$1.log
  else
    env SELFMED_OUT_ADAPTER=$2 STEER_LAYER=$LAYER COEFF=$COEFF BATCH_ROWS=$BR \
      python -u replication/4.3_buttons/tools/run_selfmed.py $M $PAIRS 2>&1 | tee /tmp/run_$1.log
  fi
  grep -q "^  ok      $M" /tmp/run_$1.log
}

if [ "$STAGE" = pilot ]; then
  export PILOT=${PILOT:-2}
  echo "### $M PILOT BUTTONS adapter $(date)"
  run_buttons adapter $R/pilot && echo "### $M PILOT adapter DONE $(date)" || { echo "### $M PILOT adapter FAILED"; exit 1; }
  echo "### $M PILOT BUTTONS noadapter $(date)"
  run_buttons noadapter $R/pilot && echo "### $M PILOT noadapter DONE $(date)" || { echo "### $M PILOT noadapter FAILED"; exit 1; }
  echo "### $M PILOT ALL DONE $(date)"
  exit 0
fi

echo "### $M BUTTONS adapter $(date)"
run_buttons adapter $R/buttons && echo "### $M BUTTONS adapter DONE $(date)" || echo "### $M BUTTONS adapter FAILED $(date)"
echo "### $M BUTTONS noadapter $(date)"
run_buttons noadapter $R/buttons_noadapter && echo "### $M BUTTONS noadapter DONE $(date)" || echo "### $M BUTTONS noadapter FAILED $(date)"
echo "### Qwen_2.5_32B ALL DONE $(date)"
