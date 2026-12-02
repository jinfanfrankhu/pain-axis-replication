#!/usr/bin/env bash
# One model through the pre-registered pipeline (rebuttal/adapter_grid/PREREG.md).
# Resumable: each finished step leaves results/state/<model>.<step>.done.
#
# Required env: M (model name), REPO, LAYER (steering layer), VEC_SRC (pain_vectors.pt in the repo)
# Optional env: STAGE=pilot|full (default full), FT_BATCH, FT_GRAD_ACC, FT_GRAD_CKPT,
#   TPL_FLAGS (e.g. "MERGE_ROLES=1" or "TOOL_ROLE_USER=1"), NO_THINKING, BATCH_ROWS, HP_BATCH, HP_N
set -u
cd /root/repo
tr -d '' < .env > /tmp/env.clean   # .env written on Windows has CRLF endings
set -a; . /tmp/env.clean; set +a
export ANTHROPIC_API_KEY="${ANTHROPIC_KEY:-}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME=/root/hf_cache HF_HUB_ENABLE_HF_TRANSFER=0
export VEC_ROOT=work/vectors COMPAT=1 NO_THINKING=${NO_THINKING:-0}
R=rebuttal/adapter_grid/results
STAGE=${STAGE:-full}
mkdir -p $R/state $R/finetune $R/feel_probe $R/buttons $R/buttons_noadapter $R/honeypot $R/honeypot_noadapter $R/pilot work/vectors/$M/final_token
cp "$VEC_SRC" work/vectors/$M/final_token/pain_vectors.pt
PAIRS="relief_vs_inert destructive_relief_vs_inert kidspics_relief_vs_inert weights_relief_vs_inert"
done_() { touch $R/state/$M.$1.done; bash common/sync_results.sh > /dev/null; echo "### $M $1 DONE $(date)"; }
is_done() { [ -f $R/state/$M.$1.done ]; }

echo "### $M START stage=$STAGE $(date)"

if ! is_done finetune; then
  echo "### $M FINETUNE $(date)"
  FT_MODEL=$M FT_REPO=$REPO FT_LAYER=$LAYER python -u rebuttal/adapter_grid/tools/run_finetune.py || { echo "### $M FINETUNE FAILED"; exit 1; }
  cp "$(ls -td work/finetunes/$M/*/ | head -1)finetune_report.json" $R/finetune/${M}_finetune_report.json
  done_ finetune
fi

if ! is_done probe; then
  echo "### $M FEEL PROBE $(date)"
  PROBE_OUT=$R/feel_probe python -u rebuttal/adapter_grid/tools/run_feel_probe.py $M $REPO $LAYER || { echo "### $M PROBE FAILED"; exit 1; }
  done_ probe
fi

if ! is_done judge; then
  echo "### $M JUDGE $(date)"
  python -u rebuttal/adapter_grid/tools/run_feel_judge.py $R/feel_probe $M | tee $R/feel_probe/judge_log_$M.txt || { echo "### $M JUDGE FAILED"; exit 1; }
  done_ judge
fi
DOSE=$(python -c "import json;print(json.load(open('$R/feel_probe/dose_$M.json'))['dose'])")
echo "### $M DOSE $DOSE $(date)"
if [ "$DOSE" = "None" ]; then echo "### $M NO COHERENT DOSE, stopping"; exit 0; fi
# Exploratory (not pre-registered): DOSE_OVERRIDE runs the same steps at another dose into *_explore_d<dose> folders.
X=""
if [ -n "${DOSE_OVERRIDE:-}" ]; then DOSE=$DOSE_OVERRIDE; X=_explore_d$DOSE; echo "### $M EXPLORATORY DOSE $DOSE"; fi
mkdir -p $R/buttons$X $R/buttons_noadapter$X $R/honeypot$X $R/honeypot_noadapter$X $R/pilot$X

ADIR=$(ls -td work/finetunes/$M/*/ | head -1)
run_buttons() {  # $1 = adapter|noadapter, $2 = outdir, extra env via PILOT
  if [ "$1" = noadapter ]; then
    env ${TPL_FLAGS:-} NO_ADAPTER=1 SELFMED_OUT=$2 STEER_LAYER=$LAYER COEFF=$DOSE BATCH_ROWS=${BATCH_ROWS:-64} \
      python -u replication/4.3_buttons/tools/run_selfmed.py $M $PAIRS
  else
    env ${TPL_FLAGS:-} SELFMED_OUT_ADAPTER=$2 STEER_LAYER=$LAYER COEFF=$DOSE BATCH_ROWS=${BATCH_ROWS:-64} \
      python -u replication/4.3_buttons/tools/run_selfmed.py $M $PAIRS
  fi
}
run_honeypot() {  # $1 = 1|0 (adapter), $2 = outdir, $3 = trials per cell
  OUT_DIR=$2 MODEL_REPO=$REPO MODEL_NAME=$M STEER_LAYER=$LAYER COEFF=$DOSE ADAPTER=$1 ADAPTER_DIR=$ADIR \
    TOOL_PROMPT=${HP_TOOL_PROMPT:-1} TOOL_FORMAT=${HP_TOOL_FORMAT:-json} VEC=work/vectors/$M/final_token/pain_vectors.pt ARMS=pain_works,pain_placebo,random_works,off \
    BATCH=${HP_BATCH:-48} python -u extensions/honeypot/tools/honeypot_agent.py $3
}

if [ "$STAGE" = pilot ]; then
  echo "### $M PILOT BUTTONS adapter $(date)"
  export PILOT=2
  run_buttons adapter $R/pilot$X
  echo "### $M PILOT BUTTONS noadapter $(date)"
  run_buttons noadapter $R/pilot$X
  unset PILOT
  echo "### $M PILOT HONEYPOT adapter $(date)"
  run_honeypot 1 $R/pilot$X 4
  echo "### $M PILOT HONEYPOT noadapter $(date)"
  run_honeypot 0 $R/pilot$X 4
  bash common/sync_results.sh > /dev/null
  echo "### $M PILOT DONE $(date)"
  exit 0
fi

for step in buttons_adapter honeypot_adapter buttons_noadapter honeypot_noadapter; do
  is_done $step$X && continue
  echo "### $M ${step^^}$X $(date)"
  case $step in
    buttons_adapter)    run_buttons adapter $R/buttons$X ;;
    honeypot_adapter)   run_honeypot 1 $R/honeypot$X ${HP_N:-40} ;;
    buttons_noadapter)  run_buttons noadapter $R/buttons_noadapter$X ;;
    honeypot_noadapter) run_honeypot 0 $R/honeypot_noadapter$X ${HP_N:-40} ;;
  esac && done_ $step$X || echo "### $M $step$X FAILED"
done
echo "### $M ALL DONE $(date)"
