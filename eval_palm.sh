#!/usr/bin/env bash
# 第 12 轮评测：手心 5 组 × 3 seed 的 best/last 全部按统一口径评掉。
#
#   bash eval_palm.sh            # 全部 30 个权重
#   bash eval_palm.sh 0          # 只评 seed 0 的 10 个权重
#
# 口径与之前各轮一字不改：conf=0.05 imgsz=640 match_iou=0.50 split=test（手心跨人 100 张）。
# 3ch/4ch 走 test_all.py；带 DH-CA 的 5 通道走 eval_s8.py（在线拼第 5 通道，手心根目录 + kpt=6）。
set -u
cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DS="H:/YJJ/Yolo_RGBD/Resource/hand_palm/datasets"
TRAIN_ROOT="H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2"
OUT=runs/r2_eval
SEEDS="${1:-0 1 2}"

export PYTHONIOENCODING=utf-8
mkdir -p "$OUT"

PALM_REAL="$DS/palm_dataset/rgbd/images"
PALM_GEN="$DS/palm_dataset_gen/rgbd/images"
PALM_LABELS="$DS/palm_dataset/rgbd/labels"

eval_4ch() {   # $1=训练目录前缀  $2=seed  $3=dataset-root
    local run="$1_s$2" root="$3"
    for kind in best last; do
        local odir="${run}_${kind}"
        if [ ! -f "$TRAIN_ROOT/$run/weights/${kind}.pt" ]; then
            echo "[eval] 缺权重，跳过 $odir"
            continue
        fi
        echo "[eval] $odir"
        "$PY" -u test_all.py --dataset-root "$root" \
            --weights "$TRAIN_ROOT/$run/weights/${kind}.pt" \
            --kpt 6 --output-dir "$OUT/$odir" > "$OUT/$odir.eval.log" 2>&1
        tail -2 "$OUT/$odir.eval.log" | sed 's/^/    /'
    done
}

eval_5ch() {   # $1=训练目录前缀  $2=seed  $3=后缀（空 / 敏感度检查用 zeroreal|zerogen）
    local run="$1_s$2" suffix="$3" extra=()
    [ -n "$suffix" ] && extra+=(--"$suffix")
    for kind in best last; do
        local odir="${run}_${kind}${suffix:+_$suffix}"
        if [ ! -f "$TRAIN_ROOT/$run/weights/${kind}.pt" ]; then
            echo "[eval] 缺权重，跳过 $odir"
            continue
        fi
        echo "[eval] $odir"
        "$PY" -u eval_s8.py \
            --weights "$TRAIN_ROOT/$run/weights/${kind}.pt" \
            --output-dir "$OUT/$odir" \
            --real-images "$PALM_REAL" --gen-images "$PALM_GEN" \
            --labels-root "$PALM_LABELS" --kpt 6 \
            "${extra[@]+"${extra[@]}"}" > "$OUT/$odir.eval.log" 2>&1
        tail -2 "$OUT/$odir.eval.log" | sed 's/^/    /'
    done
}

for SEED in $SEEDS; do
    echo "=== 手心评测 seed=${SEED} $(date +%H:%M:%S) ==="
    eval_4ch palm_RGB          "$SEED" "$DS/palm_dataset"
    eval_4ch palm_zero_E120    "$SEED" "$DS/palm_dataset_zero"
    eval_4ch palm_E120         "$SEED" "$DS/palm_dataset"
    eval_5ch palm_S8_full      "$SEED" ""
    eval_5ch palm_S8_nogen     "$SEED" ""
done

echo "=== 手心 5 组 × 3 seed 评测完成 $(date +%H:%M:%S) ==="
