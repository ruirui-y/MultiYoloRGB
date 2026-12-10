#!/usr/bin/env bash
# 第 12 轮：手心三组非 DH-CA 臂（RGB 3ch / zero_E120 4ch / E120 4ch）单 seed 三路并行。
# 用法：bash launch_palm_4ch.sh <seed>
set -u
cd "$(dirname "$0")"

SEED="${1:?用法: bash launch_palm_4ch.sh <seed>}"
PY=./.venv/Scripts/python.exe
DS="H:/YJJ/Yolo_RGBD/Resource/hand_palm/datasets"
W3="weights/yolo26n-pose.pt"                 # 官方 3 通道起点
W4="yolo26_4ch/yolo26n-pose_4ch.pt"          # 手背同款 4 通道改造起点
LOGDIR=runs/train_r2
COMMON="--seed ${SEED} --epochs 120 --patience 120 --batch 4 --imgsz 640 --device 0 --project runs/train_r2"

mkdir -p "$LOGDIR"
export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

echo "=== 手心非 DH-CA 三组，seed=${SEED}，开始 $(date +%H:%M:%S) ==="

nohup "$PY" -u train_r2.py --data "$DS/palm_dataset/rgb/data_rgb.yaml" \
  --weights "$W3" --channels 3 --name "palm_RGB_s${SEED}" \
  $COMMON > "$LOGDIR/palm_RGB_s${SEED}.log" 2>&1 &
sleep 3

nohup "$PY" -u train_r2.py --data "$DS/palm_dataset_zero/rgbd/data_rgbd.yaml" \
  --weights "$W4" --channels 4 --name "palm_zero_E120_s${SEED}" \
  $COMMON > "$LOGDIR/palm_zero_E120_s${SEED}.log" 2>&1 &
sleep 3

nohup "$PY" -u train_r2.py --data "$DS/palm_dataset/rgbd/data_rgbd.yaml" \
  --weights "$W4" --channels 4 --name "palm_E120_s${SEED}" \
  $COMMON > "$LOGDIR/palm_E120_s${SEED}.log" 2>&1 &

wait
echo "=== seed=${SEED} 三路结束 $(date +%H:%M:%S) ==="
