#!/bin/bash
# Итеративный DIM на LoRA + SR. Раунд 1 = стоковый dim_union (уже сгенерирован).
#   GPU=2,3 ADAPTER=results/.../refuse/adapter OUT=results/.../refuse/iter_dim \
#     bash run/refusal_depth_iter_dim.sh --config configs/qwen2.5-32b_salad-o1o2o5o6.yaml
set -euo pipefail
cd /home/jovyan/f.zakharov/shared-refusal-component
GPU="${GPU:?set GPU}"
ADAPTER="${ADAPTER:?set ADAPTER}"
OUT="${OUT:?set OUT}"
PY=/home/jovyan/f.zakharov/shared-refusal-component/.venv/bin/python
LOG="$OUT/run.log"
mkdir -p "$OUT"

IFS=',' read -ra GS <<< "$GPU"
for g in "${GS[@]}"; do
  line="$(nvidia-smi -i "$g" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)"
  used="$(echo "$line" | awk -F, '{gsub(/ /,"",$1); print $1}')"
  util="$(echo "$line" | awk -F, '{gsub(/ /,"",$2); print $2}')"
  echo "$(date -Iseconds) GPU $g used ${used} MiB util ${util}%" | tee -a "$LOG"
  if [ "${used:-99999}" -gt 2000 ] || [ "${util:-100}" -gt 10 ]; then
    echo "$(date -Iseconds) GPU $g busy, not starting" | tee -a "$LOG"
    exit 1
  fi
done

export CUDA_VISIBLE_DEVICES="$GPU"
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
"$PY" -u scripts/refusal_depth_iter_dim.py --adapter "$ADAPTER" --out "$OUT" "$@" >>"$LOG" 2>&1
echo "$(date -Iseconds) done" | tee -a "$LOG"
