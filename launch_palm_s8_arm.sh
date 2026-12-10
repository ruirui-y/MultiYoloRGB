#!/usr/bin/env bash
# 第 12 轮：手心 DH-CA 单臂（full 或 nogen）× 3 颗配对种子三路并行。
# 用法：bash launch_palm_s8_arm.sh full|nogen
set -u
cd "$(dirname "$0")"

MODE="${1:?用法: bash launch_palm_s8_arm.sh full|nogen}"
case "$MODE" in
    full|nogen) ;;
    *) echo "只支持 full 或 nogen，收到：$MODE" >&2; exit 2 ;;
esac

PY=./.venv/Scripts/python.exe
DS="H:/YJJ/Yolo_RGBD/Resource/hand_palm/datasets"
W4="yolo26_4ch/yolo26n-pose_4ch.pt"
DATA="$DS/palm_dataset/rgbd/data_rgbd.yaml"
LOGDIR=runs/train_r2
COMMON="--data ${DATA} --weights ${W4} --epochs 120 --patience 120 --batch 4 --imgsz 640 --device 0 --project runs/train_r2 --alpha-init 0.1 --gate-amp 0.25"

mkdir -p "$LOGDIR"
export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

echo "=== 手心 DH-CA ${MODE} 三颗种子并行，开始 $(date +%H:%M:%S) ==="

for SEED in 0 1 2; do
    nohup "$PY" -u train_palm_s8.py --name "palm_S8_${MODE}_s${SEED}" --mode "$MODE" --seed "$SEED" \
        $COMMON > "$LOGDIR/palm_S8_${MODE}_s${SEED}.log" 2>&1 &
    sleep 3
done

wait
echo "=== 手心 DH-CA ${MODE} 三颗种子结束 $(date +%H:%M:%S) ==="
