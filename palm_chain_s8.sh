#!/usr/bin/env bash
# 第 12 轮：手心 DH-CA 两臂依次跑满 3 颗配对种子（按臂并发，缩短墙钟时间）。
#   第一波：palm_S8_full_s0/s1/s2
#   第二波：palm_S8_nogen_s0/s1/s2
# 用法：nohup bash palm_chain_s8.sh > runs/palm_chain_s8.out 2>&1 &
set -u
cd "$(dirname "$0")"

bash launch_palm_s8_arm.sh full
bash launch_palm_s8_arm.sh nogen

echo "=== 手心 DH-CA 两臂 × 3 seed 全部完成 $(date +%H:%M:%S) ==="
