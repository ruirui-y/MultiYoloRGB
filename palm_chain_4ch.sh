#!/usr/bin/env bash
# 第 12 轮：手心非 DH-CA 三组（RGB / zero_E120 / E120）依次跑完 3 颗配对种子。
# 用法：nohup bash palm_chain_4ch.sh > runs/palm_chain_4ch.out 2>&1 &
set -u
cd "$(dirname "$0")"

for SEED in 0 1 2; do
  bash launch_palm_4ch.sh "$SEED"
done

echo "=== 手心非 DH-CA 三组 × 3 seed 全部完成 $(date +%H:%M:%S) ==="
