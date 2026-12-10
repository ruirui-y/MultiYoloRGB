#!/usr/bin/env bash
# 第 12 轮：等非 DH-CA 三组跑完，再接上 DH-CA 两组（5 通道臂和 4 通道臂不在同一时段抢显存）。
# 用法：nohup bash palm_chain_s8_wait.sh > runs/palm_chain_s8_wait.out 2>&1 &
set -u
cd "$(dirname "$0")"

echo "等待非 DH-CA 三组完成 $(date +%H:%M:%S)"
while ! grep -q "全部完成" runs/palm_chain_4ch.out 2>/dev/null; do
  sleep 20
done
echo "非 DH-CA 三组已完成，接着跑 DH-CA 两组 $(date +%H:%M:%S)"

bash palm_chain_s8.sh
