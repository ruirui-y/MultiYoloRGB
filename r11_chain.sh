#!/usr/bin/env bash
# 第 11 轮收尾链：等第 2 波训练 → 评第 2 波 → 起第 3 波 → 等第 3 波 → 评第 3 波 → 汇总 + 统计。
# 全程串行，避免三波训练和评测抢卡；任何一步失败都会在日志里留痕（set -u + 每步 echo）。
set -u
cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
LOG=runs/train_r2

wait_wave() {   # $1 = seed 编号
    local seed="$1" n=0
    while true; do
        n=$(grep -l "epochs completed" ${LOG}/r11_*_s${seed}.log 2>/dev/null | wc -l)
        [ "$n" -ge 3 ] && break
        sleep 20
    done
    echo "[chain] 第 ${seed} 波三路训练全部完成"
}

echo "[chain] 等第 1 波（已在跑评测，跳过）"
wait_wave 1
echo "[chain] 评第 2 波"
bash eval_r11.sh 1

echo "[chain] 起第 3 波"
nohup bash launch_r11.sh 2 > runs/launch_r11_s2.out 2>&1 &
sleep 30
wait_wave 2
echo "[chain] 评第 3 波"
bash eval_r11.sh 2

echo "[chain] 汇总"
"$PY" -u collect_r11.py
echo "[chain] 统计"
"$PY" -u stats_r11.py
echo "[chain] 第 11 轮评测链路完成"
