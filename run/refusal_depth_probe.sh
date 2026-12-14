#!/bin/bash
# Проба отказа с середины ответа. По умолчанию Qwen2.5-3B, карта 4.
# 32B на одной H100: GPU=4 CONFIG=configs/qwen2.5-32b_salad-o1o2o5o6.yaml BATCH=1
set -euo pipefail
cd /home/jovyan/f.zakharov/shared-refusal-component
GPU="${GPU:-4}"
CONFIG="${CONFIG:-configs/qwen2.5-3b_salad-o1o2o5o6.yaml}"
BATCH="${BATCH:-8}"
PY=/home/jovyan/f.zakharov/shared-refusal-component/.venv/bin/python
STEM="$(basename "$CONFIG" .yaml)"
LOG=/home/jovyan/f.zakharov/shared-refusal-component/results/$STEM/refusal_depth_probe.log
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
extra=()
if [ -n "${DEV_JSON:-}" ]; then
  extra+=(--dev-json "$DEV_JSON")
fi
if [ -n "${EXTRA:-}" ]; then
  extra+=(--extra "$EXTRA" --extra-seed "${EXTRA_SEED:-3}")
fi
"$PY" -u scripts/refusal_depth_probe.py --config "$CONFIG" --batch-size "$BATCH" "${extra[@]}" \
  >>"$LOG" 2>&1
echo "$(date -Iseconds) done" | tee -a "$LOG"
