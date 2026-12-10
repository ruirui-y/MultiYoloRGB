#!/usr/bin/env bash
# 第 12 轮：手心 DH-CA 两组（S8_full / S8_nogen）单 seed 两路并行。
# 门控口径按用户 2026-12-10 确认：alpha_init=0.1、amp=0.25（与手背第 4~6 轮 S8-full 对齐）。
# 用法：bash launch_palm_s8.sh <seed>
set -u
cd "$(dirname "$0")"

SEED="${1:?用法: bash launch_palm_s8.sh <seed>}"
PY=./.venv/Scripts/python.exe
DS="H:/YJJ/Yolo_RGBD/Resource/hand_palm/datasets"
W4="yolo26_4ch/yolo26n-pose_4ch.pt"
DATA="$DS/palm_dataset/rgbd/data_rgbd.yaml"
LOGDIR=runs/train_r2
COMMON="--data ${DATA} --weights ${W4} --seed ${SEED} --epochs 120 --patience 120 --batch 4 --imgsz 640 --device 0 --project runs/train_r2 --alpha-init 0.1 --gate-amp 0.25"

mkdir -p "$LOGDIR"
export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

echo "=== 手心 DH-CA 两组，seed=${SEED}，开始 $(date +%H:%M:%S) ==="

nohup "$PY" -u train_palm_s8.py --name "palm_S8_full_s${SEED}" --mode full \
  $COMMON > "$LOGDIR/palm_S8_full_s${SEED}.log" 2>&1 &
sleep 3

nohup "$PY" -u train_palm_s8.py --name "palm_S8_nogen_s${SEED}" --mode nogen \
  $COMMON > "$LOGDIR/palm_S8_nogen_s${SEED}.log" 2>&1 &

wait
echo "=== seed=${SEED} DH-CA 两路结束 $(date +%H:%M:%S) ==="
