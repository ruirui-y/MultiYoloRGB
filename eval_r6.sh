#!/usr/bin/env bash
# 第 6 轮评测：一次把某一批权重按统一口径评掉，落 runs/r2_eval/<目录>/summary.csv。
#
#   bash eval_r6.sh e120_5seed    # e120_26_s3/s4 的 best + last（test_all.py，4 通道）
#   bash eval_r6.sh s8full_5seed  # s8_dhca_26_s3/s4 的 best + last（eval_s8.py，5 通道）
#   bash eval_r6.sh s8open        # s8_open_26_s0/s1/s2 的 best + last
#
# 口径与之前各轮一字不改：conf=0.05 imgsz=640 match_iou=0.50 split=test（s5 的 89 帧）。
set -u
cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DATA_ROOT="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2"
TRAIN_ROOT="H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2"
OUT=runs/r2_eval

export PYTHONIOENCODING=utf-8

eval_e120() {   # $1=seed  4 通道基线走 test_all.py，输出目录沿用 e120_26_sX / e120_last_26_sX
    local seed="$1"
    local bdir="e120_26_s${seed}" ldir="e120_last_26_s${seed}"
    echo "[eval] $bdir best"
    "$PY" -u test_all.py --dataset-root "$DATA_ROOT" \
        --weights "$TRAIN_ROOT/e120_26_s${seed}/weights/best.pt" \
        --output-dir "$OUT/$bdir" > "$OUT/$bdir.eval.log" 2>&1
    echo "[eval] $ldir last"
    "$PY" -u test_all.py --dataset-root "$DATA_ROOT" \
        --weights "$TRAIN_ROOT/e120_26_s${seed}/weights/last.pt" \
        --output-dir "$OUT/$ldir" > "$OUT/$ldir.eval.log" 2>&1
}

eval_s8() {     # $1=前缀(如 s8_dhca_26) $2=seed  5 通道 S8 走 eval_s8.py
    local prefix="$1" seed="$2"
    for kind in best last; do
        local dir="${prefix}_s${seed}_${kind}"
        echo "[eval] $dir $kind"
        "$PY" -u eval_s8.py \
            --weights "$TRAIN_ROOT/${prefix}_s${seed}/weights/${kind}.pt" \
            --output-dir "$OUT/$dir" > "$OUT/$dir.eval.log" 2>&1
    done
}

case "${1:-}" in
    e120_5seed)
        for seed in 3 4; do eval_e120 "$seed"; done
        ;;
    s8full_5seed)
        for seed in 3 4; do eval_s8 s8_dhca_26 "$seed"; done
        ;;
    s8open)
        for seed in 0 1 2; do eval_s8 s8_open_26 "$seed"; done
        ;;
    *)
        echo "用法: bash eval_r6.sh e120_5seed|s8full_5seed|s8open" >&2
        exit 2
        ;;
esac

echo "[done] $1 评测结束"
