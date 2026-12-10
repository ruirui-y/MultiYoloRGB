#!/usr/bin/env bash
# 第 13 轮评测：半监督 6 组训练 × best/last = 12 个权重，全部在 s5 换人 89 帧上评。
#
#   bash eval_semi.sh            # 全部 12 个权重
#   bash eval_semi.sh 0          # 只评 seed 0 的 4 个权重
#
# 口径与之前各轮一字不改：conf=0.05 imgsz=640 match_iou=0.50 split=test（89 帧）。
# 4 通道走 test_all.py；带 DH-CA 的 5 通道走 eval_s8.py（第 5 路读 hand_r2_semi_fuse）。
set -u
cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DS="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets"
TRAIN_ROOT="H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2"
OUT=runs/r2_eval
SEEDS="${1:-0 1 2}"

export PYTHONIOENCODING=utf-8
mkdir -p "$OUT"

REAL="$DS/hand_r2_semi/rgbd/images"
GEN="$DS/hand_r2_semi_fuse/rgbd/images"
LABELS="$DS/hand_r2_semi/rgbd/labels"

eval_4ch() {   # $1=训练目录前缀  $2=seed
    local run="$1_s$2"
    for kind in best last; do
        local odir="${run}_${kind}"
        if [ ! -f "$TRAIN_ROOT/$run/weights/${kind}.pt" ]; then
            echo "[eval] 缺权重，跳过 $odir"
            continue
        fi
        echo "[eval] $odir"
        "$PY" -u test_all.py --dataset-root "$DS/hand_r2_semi" \
            --weights "$TRAIN_ROOT/$run/weights/${kind}.pt" \
            --kpt 7 --output-dir "$OUT/$odir" > "$OUT/$odir.eval.log" 2>&1
        tail -2 "$OUT/$odir.eval.log" | sed 's/^/    /'
    done
}

eval_5ch() {   # $1=训练目录前缀  $2=seed
    local run="$1_s$2"
    for kind in best last; do
        local odir="${run}_${kind}"
        if [ ! -f "$TRAIN_ROOT/$run/weights/${kind}.pt" ]; then
            echo "[eval] 缺权重，跳过 $odir"
            continue
        fi
        echo "[eval] $odir"
        "$PY" -u eval_s8.py \
            --weights "$TRAIN_ROOT/$run/weights/${kind}.pt" \
            --output-dir "$OUT/$odir" \
            --real-images "$REAL" --gen-images "$GEN" --labels-root "$LABELS" --kpt 7 \
            > "$OUT/$odir.eval.log" 2>&1
        tail -2 "$OUT/$odir.eval.log" | sed 's/^/    /'
    done
}

for SEED in $SEEDS; do
    echo "=== 半监督评测 seed=${SEED} $(date +%H:%M:%S) ==="
    eval_4ch semi_e120_26 "$SEED"
    eval_5ch semi_s8_26   "$SEED"
done

echo "=== 半监督 6 组 × best/last 评测完成 $(date +%H:%M:%S) ==="
