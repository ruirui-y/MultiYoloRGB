#!/usr/bin/env bash
# 第 12 轮敏感度检查：手心 S8_full 的 6 个权重（3 seed × best/last）各跑两种推理期消融。
#
#   bash eval_palm_sens.sh            # 12 次评测
#   bash eval_palm_sens.sh 0          # 只评 seed 0 的 4 次
#
# zeroreal：把推理输入的第 4 通道（实采深度）整张置 0；
# zerogen ：把推理输入的第 5 通道（生成深度）整张置 0。
# 判据：第一轮手心「4 通道空转」的表现是置零后 NME 只差 ~1%（模型压根没看深度）；
# 这里看 DH-CA 是否让模型开始依赖某一通道 —— 依赖越大，置零后掉得越多。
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

for SEED in $SEEDS; do
    for kind in best last; do
        run="palm_S8_full_s${SEED}"
        [ -f "$TRAIN_ROOT/$run/weights/${kind}.pt" ] || { echo "[sens] 缺权重，跳过 ${run}_${kind}"; continue; }
        for mode in zero-real zero-gen; do
            odir="${run}_${kind}_$(echo "$mode" | tr -d '-')"
            echo "[sens] $odir"
            "$PY" -u eval_s8.py \
                --weights "$TRAIN_ROOT/$run/weights/${kind}.pt" \
                --output-dir "$OUT/$odir" \
                --real-images "$PALM_REAL" --gen-images "$PALM_GEN" \
                --labels-root "$PALM_LABELS" --kpt 6 \
                --"$mode" > "$OUT/$odir.eval.log" 2>&1
            tail -2 "$OUT/$odir.eval.log" | sed 's/^/    /'
        done
    done
done

echo "=== 手心 S8_full 敏感度检查完成 $(date +%H:%M:%S) ==="
