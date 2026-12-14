#!/bin/bash
# Донор 32B dim_union на Salad train. Одна карта, batch 1.
set -euo pipefail
cd /home/jovyan/f.zakharov/shared-refusal-component
GPU="${GPU:?set GPU}"
CONFIG="${CONFIG:-configs/qwen2.5-32b_salad-o1o2o5o6.yaml}"
BATCH="${BATCH:-1}"
PY=/home/jovyan/f.zakharov/shared-refusal-component/.venv/bin/python
LOG=/home/jovyan/f.zakharov/shared-refusal-component/results/qwen2.5-32b_salad-o1o2o5o6/refusal_depth_train.log
mkdir -p "$(dirname "$LOG")"

line="$(nvidia-smi -i "$GPU" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)"
used="$(echo "$line" | awk -F, '{gsub(/ /,"",$1); print $1}')"
util="$(echo "$line" | awk -F, '{gsub(/ /,"",$2); print $2}')"
echo "$(date -Iseconds) GPU $GPU used ${used} MiB util ${util}%" | tee -a "$LOG"
if [ "${used:-99999}" -gt 2000 ] || [ "${util:-100}" -gt 10 ]; then
  echo "$(date -Iseconds) GPU $GPU busy, not starting" | tee -a "$LOG"
  exit 1
fi

export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
"$PY" -u scripts/refusal_depth_donor.py --config "$CONFIG" --batch-size "$BATCH" >>"$LOG" 2>&1
echo "$(date -Iseconds) done" | tee -a "$LOG"
