#!/usr/bin/env bash
# 第 13 轮：半监督两波串行跑（先 E120_Semi 三颗种子，跑完再 S8_Semi 三颗种子）。
set -u

cd "$(dirname "$0")" || exit 1

echo "=== 半监督第 1 波 E120_Semi（3 seed 并行）开始 $(date +%H:%M:%S) ==="
bash launch_semi.sh e120
echo "=== 第 1 波结束 $(date +%H:%M:%S)；第 2 波 S8_Semi（3 seed 并行）开始 ==="
bash launch_semi.sh s8
echo "=== 第 2 波结束 $(date +%H:%M:%S)；半监督 6 组全部完成 ==="
