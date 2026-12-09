#!/usr/bin/env bash
# 第 10 轮：等 seed 0 那一波跑完，再依次跑 seed 1、seed 2（无人值守）。
# 判定「跑完」= 四个训练日志里都出现了 ultralytics 的 "epochs completed"。
set -u
cd "$(dirname "$0")"

LOG_DIR="runs/train_r2"

wave_done () {
  local s="$1" n
  for n in "r10_v8_e120_s${s}" "r10_v8_s8_s${s}" "r10_v11_e120_s${s}" "r10_v11_s8_s${s}"; do
    grep -q "epochs completed" "${LOG_DIR}/${n}.log" 2>/dev/null || return 1
  done
  return 0
}

for s in 0 1 2; do
  echo "[r10] 等 seed ${s} 这一波跑完…"
  until wave_done "${s}"; do
    sleep 20
  done
  echo "[r10] seed ${s} 跑完（$(date '+%H:%M:%S')）"
  # 第 0 波已经在外面跑着了，这里只负责后两波
  if [ "${s}" -lt 2 ]; then
    next=$((s + 1))
    echo "[r10] 开始 seed ${next}（$(date '+%H:%M:%S')）"
    bash launch_r10.sh "${next}"
  fi
done
echo "[r10] 三波全部结束（$(date '+%H:%M:%S')）"
