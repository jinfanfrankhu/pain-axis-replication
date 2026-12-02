#!/usr/bin/env bash
# Pod entry point: environment setup (once), then one model through pod_job_model.sh.
# Usage (env as pod_job_model.sh): bash rebuttal/adapter_grid/jobs/pod_master.sh
set -u
cd /root/repo
if [ ! -f /root/.env_ready ]; then
  echo "### SETUP $(date)"
  bash common/setup_pod.sh || { echo "### SETUP FAILED"; exit 1; }
  pip install -q peft anthropic hf_transfer || { echo "### SETUP FAILED (extras)"; exit 1; }
  python -c "import peft, anthropic; print('extras ok', peft.__version__, anthropic.__version__)"
  touch /root/.env_ready
fi
bash rebuttal/adapter_grid/jobs/pod_job_model.sh
echo "### MASTER END $M $(date)"
