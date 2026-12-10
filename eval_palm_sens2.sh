#!/usr/bin/env bash
# 第 12 轮敏感度检查（按种子三路并行）：手心 S8_full 推理期置零实采深度 / 生成深度。
# 用法：nohup bash eval_palm_sens2.sh > runs/eval_palm_sens.out 2>&1 &
set -u
cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DS="H:/YJJ/Yolo_RGBD/Resource/hand_palm/datasets"
TR="H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2"
OUT=runs/r2_eval

export PYTHONIOENCODING=utf-8
mkdir -p "$OUT"

one_seed() {   # $1=seed
    local seed="$1" kind mode suf odir
    for kind in best last; do
        for mode in zero-real zero-gen; do
            suf=$(echo "$mode" | tr -d "-")
            odir="palm_S8_full_s${seed}_${kind}_${suf}"
            [ -f "$TR/palm_S8_full_s${seed}/weights/${kind}.pt" ] || {
                echo "[sens] 缺权重，跳过 $odir"
                continue
            }
            "$PY" -u eval_s8.py \
                --weights "$TR/palm_S8_full_s${seed}/weights/${kind}.pt" \
                --output-dir "$OUT/$odir" \
                --real-images "$DS/palm_dataset/rgbd/images" \
                --gen-images "$DS/palm_dataset_gen/rgbd/images" \
                --labels-root "$DS/palm_dataset/rgbd/labels" --kpt 6 \
                --"$mode" > "$OUT/$odir.eval.log" 2>&1
            echo "[sens] $odir"
        done
    done
    echo "[sens] seed=${seed} 完成 $(date +%H:%M:%S)"
}

for SEED in 0 1 2; do
    one_seed "$SEED" &
    sleep 2
done
wait

echo "=== 手心 S8_full 敏感度检查全部完成 $(date +%H:%M:%S) ==="
