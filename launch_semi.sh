#!/usr/bin/env bash
# 第 13 轮：半监督伪标签微调（E120_Semi 4 通道 / S8_Semi 5 通道 + DH-CA），各 3 颗配对种子。
#
#   bash launch_semi.sh e120     # 第 1 波：E120_Semi 的 seed 0/1/2（4 通道，快）
#   bash launch_semi.sh s8       # 第 2 波：S8_Semi   的 seed 0/1/2（5 通道 + DH-CA）
#
# 口径与第 6 轮的 E120 / S8-full 逐项一致：
#   epochs=120 patience=120 batch=4 imgsz=640 hsv=0 fliplr=0 mosaic=0
#   lr0=0.0005 lrf=0.01 warmup_epochs=10 amp=False workers=0 deterministic=True
#   S8 侧 alpha_init=0.1、门控幅度 0.25（与手背一致）
set -u

cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DATA="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2_semi/rgbd/data_rgbd.yaml"
GEN="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2_semi_fuse/rgbd/images"
START="yolo26_4ch/yolo26n-pose_4ch.pt"
LOGDIR=runs/train_r2
MODE="${1:-}"

export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

case "$MODE" in
  e120|s8) ;;
  *) echo "用法: bash launch_semi.sh e120|s8" >&2; exit 2 ;;
esac

mkdir -p "$LOGDIR"

start_e120() {   # $1=seed
  local seed="$1" name="semi_e120_26_s${seed}"
  echo "启动 $name（4 通道基线，146 真值 + 189 伪标签）"
  nohup "$PY" -u train_r2.py \
    --data "$DATA" --weights "$START" --name "$name" \
    --seed "$seed" --epochs 120 --patience 120 --batch 4 --imgsz 640 \
    --channels 4 --device 0 --project runs/train_r2 \
    > "$LOGDIR/$name.log" 2>&1 &
  sleep 3
}

start_s8() {     # $1=seed
  local seed="$1" name="semi_s8_26_s${seed}"
  echo "启动 $name（5 通道 + DH-CA，第 5 路读 hand_r2_semi_fuse）"
  nohup "$PY" -u train_s8.py \
    --data "$DATA" --weights "$START" --name "$name" --gen-images "$GEN" \
    --seed "$seed" --epochs 120 --patience 120 --batch 4 --imgsz 640 \
    --device 0 --project runs/train_r2 --mode full --reduction 8 \
    > "$LOGDIR/$name.log" 2>&1 &
  sleep 3
}

if [ "$MODE" = "e120" ]; then
  for seed in 0 1 2; do start_e120 "$seed"; done
else
  for seed in 0 1 2; do start_s8 "$seed"; done
fi

wait
echo "本波（$MODE）3 组训练全部结束 $(date +%H:%M:%S)"
