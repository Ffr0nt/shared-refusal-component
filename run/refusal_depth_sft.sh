#!/bin/bash
# LoRA-SFT, без аблитерации; SR — адаптер и адаптер+dim_union.
# GPU — одна карта или список через запятую (device_map=auto). DATA — jsonl {instruction, prefix, tail, mode}.
#   GPU=3 DATA=.../refuse.jsonl OUT=results/qwen2.5-3b_salad-o1o2o5o6/refusal_depth_sft/refuse \
#     bash run/refusal_depth_sft.sh --mode refuse
#   GPU=2,3 DATA=.../refuse.jsonl OUT=results/qwen2.5-32b_salad-o1o2o5o6/refusal_depth_sft/refuse \
#     bash run/refusal_depth_sft.sh --config configs/qwen2.5-32b_salad-o1o2o5o6.yaml \
#       --mode refuse --batch-size 1 --grad-accum 16 --gen-batch 1
set -euo pipefail
cd /home/jovyan/f.zakharov/shared-refusal-component
GPU="${GPU:?set GPU}"
DATA="${DATA:?set DATA jsonl}"
OUT="${OUT:-results/qwen2.5-3b_salad-o1o2o5o6/refusal_depth_sft}"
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
"$PY" -c "import peft" 2>/dev/null || uv add peft
"$PY" -u scripts/refusal_depth_sft.py --data "$DATA" --out "$OUT" "$@" >>"$LOG" 2>&1
echo "$(date -Iseconds) done" | tee -a "$LOG"
