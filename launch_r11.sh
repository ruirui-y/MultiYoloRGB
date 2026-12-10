#!/usr/bin/env bash
# 第 11 轮：几何拓扑损失（Geo-Topology Loss）三组 × 三 seed 训练启动器
#
# 用法：
#   nohup bash launch_r11.sh 0 > runs/launch_r11_s0.out 2>&1 &     # 第 1 波（seed 0）
#   nohup bash launch_r11.sh 1 > runs/launch_r11_s1.out 2>&1 &     # 第 2 波（seed 1）
#   nohup bash launch_r11.sh 2 > runs/launch_r11_s2.out 2>&1 &     # 第 3 波（seed 2）
#
# 三组（全部 26n、同一 4 通道起点、同一 hand_r2 划分、同一配方）：
#   r11_e120_geo_s{N}     E120 结构（4 通道，无 DH-CA）+ 温和档几何项
#   r11_s8_geo_low_s{N}   S8 结构（5 通道 + DH-CA）+ 同一温和档 λ
#   r11_s8_geo_high_s{N}  S8 结构 + 3.51 倍 λ（较强档）
#
# λ 的来历（calib_r11_geo.py 实测，不是拍脑袋）：
#   温和档 λ=0.69：S8 结构 L_geo/pose_loss=10.85%、E120 结构 10.76% → 几何项约占 pose_loss 7.5%
#   较强档 λ=2.42：= 0.69 × 3.51 → 几何项约占 pose_loss 26%
#
# 注意：
#   - 后台 job 的父进程带 wait，**不要 job_kill**，会把三路训练一起杀掉
#   - 产物在 ..\yolov8_rgbd_detection\runs\pose\runs\train_r2\ 下（ultralytics 的 project 根）
#   - 日志在 runs/train_r2/<实验名>.log

set -u
cd "$(dirname "$0")"

PY=./.venv/Scripts/python.exe
DATA="H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2/rgbd/data_rgbd.yaml"
START="yolo26_4ch/yolo26n-pose_4ch.pt"
LOGDIR=runs/train_r2

SEED="${1:?用法: bash launch_r11.sh <seed 0|1|2>}"

export PYTHONIOENCODING=utf-8
export CUDA_VISIBLE_DEVICES=0

mkdir -p "$LOGDIR"

# 第 1 路：E120 结构（4 通道）+ 温和档
name="r11_e120_geo_s${SEED}"
nohup "$PY" -u train_r11.py \
  --data "$DATA" --weights "$START" --name "$name" --seed "$SEED" \
  --dhca off --geo-lambda 0.69 --epochs 120 --patience 120 \
  --batch 4 --imgsz 640 --device 0 --project runs/train_r2 \
  > "$LOGDIR/$name.log" 2>&1 &
sleep 3

# 第 2 路：S8 结构（5 通道 + DH-CA）+ 同一温和档
name="r11_s8_geo_low_s${SEED}"
nohup "$PY" -u train_r11.py \
  --data "$DATA" --weights "$START" --name "$name" --seed "$SEED" \
  --dhca on --geo-lambda 0.69 --epochs 120 --patience 120 \
  --batch 4 --imgsz 640 --device 0 --project runs/train_r2 \
  > "$LOGDIR/$name.log" 2>&1 &
sleep 3

# 第 3 路：S8 结构 + 较强档
name="r11_s8_geo_high_s${SEED}"
nohup "$PY" -u train_r11.py \
  --data "$DATA" --weights "$START" --name "$name" --seed "$SEED" \
  --dhca on --geo-lambda 2.42 --epochs 120 --patience 120 \
  --batch 4 --imgsz 640 --device 0 --project runs/train_r2 \
  > "$LOGDIR/$name.log" 2>&1 &
sleep 3

echo "seed ${SEED} 三路已启动："
echo "  $LOGDIR/r11_e120_geo_s${SEED}.log"
echo "  $LOGDIR/r11_s8_geo_low_s${SEED}.log"
echo "  $LOGDIR/r11_s8_geo_high_s${SEED}.log"
wait
echo "seed ${SEED} 三路全部结束"
