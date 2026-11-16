#!/usr/bin/env bash
# Задача 17 плана dim-purity (16.11): ответы для судьи по компоненте без DIM (w:rdo_only) и остатку
# DIM относительно неё (dim_union⊥w:rdo_only) на 12 моделях salad. Этап 06 — снятие отказа на
# StrongREJECT, этап 09 — вызов отказа на harmless_test. Оба этапа дописывают только недостающие
# направления: готовые ответы (none, w:all, DIM, RDO…) не пересчитываются.
#
# Две очереди по одной карте (не больше двух карт сразу, см. SSH-WORKFLOW), Qwen2.5-32B — в конце
# на двух картах. Каждая модель — своя tmux-сессия fz-rdo-<модель> на сокете -L fz. Ход — в
# results/piles/rdo-only.status (строки «ok <модель>» читает scripts/judge_mac.sh).
#
#   tmux -L fz new-session -d -s fz-rdo-watch "bash run/rdo_only.sh 2>&1 | tee -a results/piles/rdo-only.log"
#   tail -f results/piles/rdo-only.status
#
# Судья потом с Mac (OpenRouter с сервера недоступен):
#   MODELS="qwen2.5-1.5b llama3.2-1b …" bash scripts/judge_mac.sh
#
# Env: LANE_A, LANE_B, BIG (списки моделей), STEPS ("06 09"), INTERVAL (60), MAX_USED_MIB, CONFIRM —
# как в scripts/wait_gpus.sh.
set -uo pipefail
export PATH="$HOME/.cargo/bin:$HOME/.local/bin:$PATH"
cd "$(dirname "$0")/.."
STATUS=results/piles/rdo-only.status
CLAIMS=results/piles/.rdo-only.claims       # карты, занятые нашими очередями (чтобы не схватить одну и ту же)
STEPS="${STEPS:-06 09}"
export INTERVAL="${INTERVAL:-60}"
mkdir -p results/piles
log() { echo "[$(date '+%F %T')] $*" >> "$STATUS"; echo "[$(date '+%F %T')] $*"; }

if [[ "${1:-}" == --job ]]; then            # внутри tmux-сессии: одна модель, этапы подряд
  M=$2 GPU=$3
  export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
  export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  CONFIG=configs/${M}_salad-o1o2o5o6.yaml GPU=$GPU STEPS="$STEPS" bash scripts/pipeline.sh
  rc=$?
  echo "$rc" > "results/piles/.fz-rdo-${M//./_}.rc"
  exit "$rc"
fi

# Ждёт N карт среди не занятых нашими очередями и помечает их своими (под flock: очереди не гонятся).
claim() {
  local n=$1 all free gpu
  all=$(nvidia-smi --query-gpu=index --format=csv,noheader | tr '\n' ' ')
  while true; do
    exec 9>"$CLAIMS.lock"; flock 9
    free=""
    for g in $all; do grep -qx "$g" "$CLAIMS" 2>/dev/null || free+="$g "; done
    # пустой GPUS wait_gpus понимает как «все карты» — поэтому без свободных просто ждём
    if [[ -n "${free// }" ]] && gpu=$(GPUS="$free" CONFIRM=1 INTERVAL=1 timeout 5 bash scripts/wait_gpus.sh "$n" 2>/dev/null); then
      tr ',' '\n' <<< "$gpu" >> "$CLAIMS"
      flock -u 9; echo "$gpu"; return 0
    fi
    flock -u 9
    sleep "$INTERVAL"
  done
}
release() { local g; for g in ${1//,/ }; do sed -i "/^$g\$/d" "$CLAIMS"; done; }

run_model() {                                # $1 — модель, $2 — число карт
  local M=$1 n=$2 GPU SESSION LOGF rc
  log "жду $n карт(ы) для $M"
  GPU=$(claim "$n")
  SESSION=fz-rdo-${M//./_}
  LOGF=results/piles/rdo-only-$M-$(date +%Y%m%d-%H%M%S).log
  rm -f "results/piles/.$SESSION.rc"
  tmux -L fz new-session -d -s "$SESSION" -c "$PWD" "bash run/rdo_only.sh --job $M $GPU 2>&1 | tee $LOGF"
  log "$M на GPU $GPU — сессия $SESSION, лог $LOGF"
  # Отметку о карте снимаем только в конце сессии: пока модель грузится, nvidia-smi показывает карту
  # пустой, и без отметки вторая очередь села бы на неё же.
  while tmux -L fz has-session -t "$SESSION" 2>/dev/null; do sleep 60; done
  release "$GPU"
  rc=$(cat "results/piles/.$SESSION.rc" 2>/dev/null || echo "?"); rm -f "results/piles/.$SESSION.rc"
  if [[ "$rc" == 0 ]]; then log "ok $M"; else log "FAIL $M (rc=$rc) — см. $LOGF"; fi
}

lane() { local M; for M in $1; do run_model "$M" 1; done; }

LANE_A="${LANE_A:-qwen2.5-1.5b llama3.2-1b llama3.2-3b qwen2.5-3b phi4-mini qwen2.5-7b}"
LANE_B="${LANE_B:-llama3-8b llama3.1-8b gemma2-9b qwen2.5-14b phi4}"
BIG="${BIG:-qwen2.5-32b}"                    # 65 ГБ в bf16 + KV на батч 32 — две карты, как в launch/

: > "$CLAIMS"
log "started steps=[$STEPS] A=[$LANE_A] B=[$LANE_B] big=[$BIG]"
lane "$LANE_A" & PA=$!
sleep 5
lane "$LANE_B" & PB=$!
wait "$PA" "$PB"
for M in $BIG; do run_model "$M" 2; done
log "finished"
