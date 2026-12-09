#!/usr/bin/env bash
# 第 10 轮评测：把 4 组 × 3 seed 的 best/last 全部按统一口径评掉。
#
#   bash eval_r10.sh            # 全部 24 个权重
#   bash eval_r10.sh 0          # 只评 seed 0 的 8 个权重
#
# 口径与之前各轮一字不改：conf=0.05 imgsz=640 match_iou=0.50 split=test（s5 的 89 帧）。
# 4 通道基线（v8/v11 的 E120）走 test_all.py；带 DH-CA 的（v8/v11 的 S8）走 eval_s8.py（在线拼 5 通道）。
set -u
cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DATA_ROOT="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2"
TRAIN_ROOT="H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2"
OUT=runs/r2_eval
SEEDS="${1:-0 1 2}"

export PYTHONIOENCODING=utf-8
mkdir -p "$OUT"

eval_one() {   # $1=训练目录名(不含 seed)  $2=seed  $3=train|s8
    local prefix="$1" seed="$2" kind_mode="$3"
    local run="${prefix}_s${seed}"
    for kind in best last; do
        local odir="${run}_${kind}"
        if [ ! -f "$TRAIN_ROOT/$run/weights/${kind}.pt" ]; then
            echo "[eval] 缺权重，跳过 $odir"
            continue
        fi
        echo "[eval] $odir"
        if [ "$kind_mode" = "s8" ]; then
            "$PY" -u eval_s8.py \
                --weights "$TRAIN_ROOT/$run/weights/${kind}.pt" \
                --output-dir "$OUT/$odir" > "$OUT/$odir.eval.log" 2>&1
        else
            "$PY" -u test_all.py --dataset-root "$DATA_ROOT" \
                --weights "$TRAIN_ROOT/$run/weights/${kind}.pt" \
                --output-dir "$OUT/$odir" > "$OUT/$odir.eval.log" 2>&1
        fi
        tail -2 "$OUT/$odir.eval.log" | sed 's/^/    /'
    done
}

for seed in $SEEDS; do
    eval_one r10_v8_e120  "$seed" train
    eval_one r10_v8_s8    "$seed" s8
    eval_one r10_v11_e120 "$seed" train
    eval_one r10_v11_s8   "$seed" s8
done

echo "评测完成"
