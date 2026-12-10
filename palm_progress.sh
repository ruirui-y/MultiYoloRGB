#!/usr/bin/env bash
# 第 12 轮进度速查：一条命令看清四条链（4ch 三组 / DH-CA 两组 / 评测 / 敏感度）跑到哪了。
# 用法：bash palm_progress.sh
set -u
cd "$(dirname "$0")" || exit 1

echo "===== 波次脚本输出 ====="
for f in runs/palm_chain_4ch.out runs/palm_chain_s8_wait.out runs/palm_chain_s8.out; do
    if [ -f "$f" ]; then
        echo "--- $f ---"
        tail -6 "$f"
    fi
done

echo
echo "===== 各组最新轮次 / 完成情况 ====="
TRAIN_ROOT="H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2"
for group in palm_RGB palm_zero_E120 palm_E120 palm_S8_full palm_S8_nogen; do
    for seed in 0 1 2; do
        log="runs/train_r2/${group}_s${seed}.log"
        if [ ! -f "$log" ]; then
            printf '  %-18s 未开始\n' "${group}_s${seed}"
            continue
        fi
        epoch=$(tr '\r' '\n' < "$log" | grep -oE "[0-9]{1,3}/120" | tail -1 | sed 's|/120||')
        done_flag=$(grep -c "epochs completed" "$log" 2>/dev/null || true)
        weights=$([ -f "$TRAIN_ROOT/${group}_s${seed}/weights/best.pt" ] && echo "有权重" || echo "-")
        printf '  %-18s 轮次 %-8s 完成=%s %s\n' "${group}_s${seed}" "${epoch:-?}/120" "$done_flag" "$weights"
    done
done

echo
echo "===== 评测目录（runs/r2_eval 下 palm_*）====="
ls -d runs/r2_eval/palm_* 2>/dev/null | wc -l | sed 's/^/  已生成目录数: /'

echo
echo "===== GPU ====="
nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader
