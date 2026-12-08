#!/usr/bin/env bash
# S7（HMA-DDF）三路并行训练启动器。
# 每路一个 seed，超参与 E120 对齐：epochs 120 / patience 120（跑满，不用早停）。
set -u
cd "$(dirname "$0")"

PY=./.venv/Scripts/python.exe
DATA="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2/rgbd/data_rgbd.yaml"
START="yolo26_4ch/yolo26n-pose_4ch.pt"
LOGDIR=runs/train_r2
mkdir -p "$LOGDIR"

export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

for seed in 0 1 2; do
    name="s7_hmadf_26_s${seed}"
    echo "[launch] $name seed=$seed -> $LOGDIR/$name.log"
    nohup "$PY" -u train_s7.py \
        --data "$DATA" \
        --weights "$START" \
        --name "$name" \
        --seed "$seed" \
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
echo "[done] 三路结束"