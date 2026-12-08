#!/usr/bin/env bash
# S8 消融三路并行启动器（第 5 轮 id/nogen，第 6 轮加 open）。
# 一次跑一个模式 × 3 seed，超参与 E120 / S8-full 逐项一致（120 轮跑满，不用早停）。
#
# 用法：
#   bash launch_s8_ablation.sh id      → s8_id_26_s{0,1,2}
#   bash launch_s8_ablation.sh nogen   → s8_nogen_26_s{0,1,2}
#   bash launch_s8_ablation.sh open    → s8_open_26_s{0,1,2}
set -u
cd "$(dirname "$0")"

MODE="${1:-}"
case "$MODE" in
    id|nogen|open) ;;
    *) echo "用法: bash launch_s8_ablation.sh id|nogen|open"; exit 2 ;;
esac

PY=./.venv/Scripts/python.exe
DATA="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2/rgbd/data_rgbd.yaml"
START="yolo26_4ch/yolo26n-pose_4ch.pt"
LOGDIR=runs/train_r2
mkdir -p "$LOGDIR"

export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

for seed in 0 1 2; do
    name="s8_${MODE}_26_s${seed}"
    echo "[launch] $name mode=$MODE seed=$seed -> $LOGDIR/$name.log"
    nohup "$PY" -u train_s8.py \
        --data "$DATA" \
        --weights "$START" \
        --name "$name" \
        --seed "$seed" \
        --mode "$MODE" \
        --epochs 120 \
        --patience 120 \
        --batch 4 \
        --imgsz 640 \
        --device 0 \
        --project runs/train_r2 \
        > "$LOGDIR/$name.log" 2>&1 &
    sleep 3
done

wait
echo "[done] $MODE 三路结束"
