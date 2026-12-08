#!/usr/bin/env bash
# 第 6 轮补齐 seed：E120（4 通道基线）与 S8-full 各补 seed 3/4。
#
#   bash launch_r6_seeds.sh e120    # 2 路并行：e120_26_s3 / e120_26_s4
#   bash launch_r6_seeds.sh s8      # 2 路并行：s8_dhca_26_s3 / s8_dhca_26_s4
#
# 超参口径与已有的 s0/s1/s2 完全一致（epochs=120 patience=120 batch=4 imgsz=640
# hsv=0 fliplr=0 mosaic=0 lr0=0.0005 lrf=0.01 warmup_epochs=10 amp=False workers=0）。
set -u

cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DATA="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2/rgbd/data_rgbd.yaml"
START="yolo26_4ch/yolo26n-pose_4ch.pt"
LOGDIR=runs/train_r2

export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

WHICH="${1:-}"
mkdir -p "$LOGDIR"

case "$WHICH" in
  e120)
    for seed in 3 4; do
      name="e120_26_s${seed}"
      echo "启动 $name（seed=$seed）"
      nohup "$PY" -u train_r2.py \
        --data "$DATA" --weights "$START" --name "$name" \
        --seed "$seed" --epochs 120 --patience 120 --batch 4 --imgsz 640 \
        --device 0 --project runs/train_r2 \
        > "$LOGDIR/$name.log" 2>&1 &
      sleep 3
    done
    ;;
  s8)
    for seed in 3 4; do
      name="s8_dhca_26_s${seed}"
      echo "启动 $name（seed=$seed，mode=full）"
      nohup "$PY" -u train_s8.py \
        --data "$DATA" --weights "$START" --name "$name" \
        --seed "$seed" --epochs 120 --patience 120 --batch 4 --imgsz 640 \
        --device 0 --project runs/train_r2 --mode full \
        > "$LOGDIR/$name.log" 2>&1 &
      sleep 3
    done
    ;;
  *)
    echo "用法: bash launch_r6_seeds.sh e120|s8" >&2
    exit 2
    ;;
esac

wait
echo "本批训练全部结束：$WHICH"
