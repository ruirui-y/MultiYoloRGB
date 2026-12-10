#!/usr/bin/env bash
# 第 12 轮：手心 DH-CA 两臂 12 个权重 + S8_full 推理期敏感度，按种子三路并行评掉。
#
#   bash eval_palm_s8_parallel.sh        # 3 个 worker（seed 0/1/2）
#
# 每个 worker 负责一颗种子的：
#   palm_S8_full_s<seed>_{best,last}                  正式成绩
#   palm_S8_nogen_s<seed>_{best,last}                 消融对照
#   palm_S8_full_s<seed>_{best,last}_zeroreal         敏感度：实采深度置零
#   palm_S8_full_s<seed>_{best,last}_zerogen          敏感度：生成深度置零
set -u
cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
DS="H:/YJJ/Yolo_RGBD/Resource/hand_palm/datasets"
TRAIN_ROOT="H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2"
OUT=runs/r2_eval

PALM_REAL="$DS/palm_dataset/rgbd/images"
PALM_GEN="$DS/palm_dataset_gen/rgbd/images"
PALM_LABELS="$DS/palm_dataset/rgbd/labels"

export PYTHONIOENCODING=utf-8
mkdir -p "$OUT"

one() {   # $1=训练目录前缀  $2=seed  $3=kind  $4=后缀（空 / zeroreal / zerogen）
    local run="$1_s$2" kind="$3" suffix="$4" extra=()
    # eval_s8.py 的开关带连字符（--zero-real / --zero-gen），目录后缀不带
    case "$suffix" in
        zeroreal) extra+=(--zero-real) ;;
        zerogen)  extra+=(--zero-gen) ;;
    esac
    local odir="${run}_${kind}${suffix:+_$suffix}"
    if [ ! -f "$TRAIN_ROOT/$run/weights/${kind}.pt" ]; then
        echo "[eval] 缺权重，跳过 $odir"
        return
    fi
    echo "[eval] $odir"
    "$PY" -u eval_s8.py \
        --weights "$TRAIN_ROOT/$run/weights/${kind}.pt" \
        --output-dir "$OUT/$odir" \
        --real-images "$PALM_REAL" --gen-images "$PALM_GEN" \
        --labels-root "$PALM_LABELS" --kpt 6 \
        "${extra[@]+"${extra[@]}"}" > "$OUT/$odir.eval.log" 2>&1
    tail -2 "$OUT/$odir.eval.log" | sed 's/^/    /'
}

worker() {   # $1=seed  $2=臂（full / nogen / all）
    local seed="$1" arm="${2:-all}"
    if [ "$arm" = "all" ] || [ "$arm" = "full" ]; then
        for kind in best last; do
            one palm_S8_full "$seed" "$kind" ""
        done
        for kind in best last; do
            one palm_S8_full "$seed" "$kind" zeroreal
            one palm_S8_full "$seed" "$kind" zerogen
        done
    fi
    if [ "$arm" = "all" ] || [ "$arm" = "nogen" ]; then
        for kind in best last; do
            one palm_S8_nogen "$seed" "$kind" ""
        done
    fi
    echo "[worker] seed=${seed} 臂=${arm} 完成 $(date +%H:%M:%S)"
}

ARM="${1:-all}"
for SEED in 0 1 2; do
    worker "$SEED" "$ARM" &
    sleep 2
done
wait

echo "=== 手心 DH-CA 评测（臂=${ARM}）+ 敏感度全部完成 $(date +%H:%M:%S) ==="
