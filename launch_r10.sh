#!/usr/bin/env bash
# 第 10 轮：跨骨干泛化（YOLOv8n-pose / YOLO11n-pose × E120 / S8）共 12 组。
#
#   bash launch_r10.sh 0      # 第 1 波：seed 0 的 4 组（v8_e120 / v8_s8 / v11_e120 / v11_s8）
#   bash launch_r10.sh 1      # 第 2 波：seed 1
#   bash launch_r10.sh 2      # 第 3 波：seed 2
#
# 口径与 YOLO26 的 E120 / S8-full 逐项一致：
#   epochs=120 patience=120 batch=4 imgsz=640 hsv=0 fliplr=0 mosaic=0
#   lr0=0.0005 lrf=0.01 warmup_epochs=10 amp=False workers=0 deterministic=True
# alpha_init 用 0.1（与第 4~6 轮 YOLO26 S8 同配方；0.0 会让注意力卷积在首步梯度恒 0，
# 单元测试 test_r10_units.py 已量到 2/16 vs 16/16 的差别）。
set -u

cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DATA="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2/rgbd/data_rgbd.yaml"
V8="yolo11_4ch/yolov8n-pose_4ch.pt"
V11="yolo11_4ch/yolo11n-pose_4ch.pt"
LOGDIR=runs/train_r2
SEED="${1:-}"

export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

if [ -z "$SEED" ]; then
  echo "用法: bash launch_r10.sh 0|1|2" >&2
  exit 2
fi

mkdir -p "$LOGDIR"

start_e120() {   # $1=代号(v8/v11)  $2=起点权重
  local tag="$1" start="$2" name="r10_${1}_e120_s${SEED}"
  echo "启动 $name（seed=$SEED，4 通道基线）"
  nohup "$PY" -u train_r2.py \
    --data "$DATA" --weights "$start" --name "$name" \
    --seed "$SEED" --epochs 120 --patience 120 --batch 4 --imgsz 640 \
    --channels 4 --device 0 --project runs/train_r2 \
    > "$LOGDIR/$name.log" 2>&1 &
  sleep 3
}

start_s8() {     # $1=代号(v8/v11)
  local tag="$1" name="r10_${1}_s8_s${SEED}"
  echo "启动 $name（seed=$SEED，DH-CA）"
  nohup "$PY" -u train_s8_generic.py \
    --backbone "$tag" --data "$DATA" --name "$name" \
    --seed "$SEED" --epochs 120 --patience 120 --batch 4 --imgsz 640 \
    --device 0 --project runs/train_r2 --mode full --alpha-init 0.1 --gate-amp 0.25 \
    > "$LOGDIR/$name.log" 2>&1 &
  sleep 3
}

start_e120 v8 "$V8"
start_s8   v8
start_e120 v11 "$V11"
start_s8   v11

wait
echo "本波（seed=$SEED）4 组训练全部结束"
