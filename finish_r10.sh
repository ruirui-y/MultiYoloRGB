#!/usr/bin/env bash
# 第 10 轮收尾链（无人值守）：等 12 组训练 → 评测 24 个权重 → 参数量/GFLOPs → FPS → 汇总统计 → 生成文档小节正文。
#
# 用法：nohup bash finish_r10.sh > runs/finish_r10.out 2>&1 &
# 进度看 runs/finish_r10.out；全部跑完会写 runs/r2_eval/r10_finish.done
set -u
cd "$(dirname "$0")" || exit 1

PY=./.venv/Scripts/python.exe
LOG_DIR=runs/train_r2
TRAIN_ROOT="H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2"
DONE=runs/r2_eval/r10_finish.done
rm -f "$DONE"

echo "[$(date '+%H:%M:%S')] 等 12 组训练跑完…"
while true; do
  n=0
  for seed in 0 1 2; do
    for tag in r10_v8_e120_s${seed} r10_v8_s8_s${seed} r10_v11_e120_s${seed} r10_v11_s8_s${seed}; do
      grep -q "epochs completed" "${LOG_DIR}/${tag}.log" 2>/dev/null && n=$((n + 1))
    done
  done
  echo "[$(date '+%H:%M:%S')] 已完成 ${n}/12"
  [ "$n" -ge 12 ] && break
  sleep 60
done

echo "[$(date '+%H:%M:%S')] 训练全部结束，开始评测"
bash eval_r10.sh

echo "[$(date '+%H:%M:%S')] 评测结束，测参数量与 GFLOPs"
"$PY" -u measure_params_flops.py

echo "[$(date '+%H:%M:%S')] 测推理速度（CUDA Graph，FP32，batch=1，640×640）"
"$PY" -u bench_fps.py --precisions fp32 \
  --pairs "v8_E120|${TRAIN_ROOT}/r10_v8_e120_s0/weights/best.pt|4,v8_S8|${TRAIN_ROOT}/r10_v8_s8_s0/weights/best.pt|5,v11_E120|${TRAIN_ROOT}/r10_v11_e120_s0/weights/best.pt|4,v11_S8|${TRAIN_ROOT}/r10_v11_s8_s0/weights/best.pt|5" \
  --out runs/r2_eval/fps_bench_r10.csv

echo "[$(date '+%H:%M:%S')] 汇总统计"
"$PY" -u collect_r10.py
"$PY" -u stats_r10.py
"$PY" -u make_r10_section.py

echo "[$(date '+%H:%M:%S')] 全链完成" | tee "$DONE"
