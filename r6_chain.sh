#!/usr/bin/env bash
# 第 6 轮收官验证：按批串起来跑，每批最多 3 路并行。
#
#   批 1  e120_26_s3 / s4            （2 路，train_r2.py）
#   批 2  s8_dhca_26_s3 / s4         （2 路，train_s8.py --mode full）
#   批 3  s8_open_26_s0 / s1 / s2    （3 路，train_s8.py --mode open）
#
# 每批跑完立刻评测对应权重，最后汇总台账，供人工核对。
set -u
cd "$(dirname "$0")"

PY=./.venv/Scripts/python.exe
LOGDIR=runs/train_r2

# 等某个训练日志出现 ultralytics 的收尾行，超时 100 分钟就放弃
wait_train() {
    local name="$1" waited=0
    while ! grep -q "epochs completed" "$LOGDIR/$name.log" 2>/dev/null; do
        sleep 20
        waited=$((waited + 20))
        if [ "$waited" -gt 6000 ]; then
            echo "[chain] 等待 $name 超时（>100 分钟），中止"
            return 1
        fi
    done
    echo "[chain] $name 已跑满（等待 ${waited}s）"
}

echo "[chain] ===== 开始：$(date '+%F %T') ====="

# 批 1 已经在跑（launch_r6_seeds.sh e120），这里只等
wait_train e120_26_s3 || exit 1
wait_train e120_26_s4 || exit 1
echo "[chain] 批 1 评测（E120 s3/s4 best+last）"
bash eval_r6.sh e120_5seed

echo "[chain] 批 2 起飞：S8-full s3/s4"
bash launch_r6_seeds.sh s8
wait_train s8_dhca_26_s3 || exit 1
wait_train s8_dhca_26_s4 || exit 1
echo "[chain] 批 2 评测（S8-full s3/s4 best+last）"
bash eval_r6.sh s8full_5seed

echo "[chain] 5 seed 台账汇总"
"$PY" collect_5seed.py
"$PY" stats_5seed.py

echo "[chain] 批 3 起飞：S8-open s0/s1/s2"
bash launch_s8_ablation.sh open
wait_train s8_open_26_s0 || exit 1
wait_train s8_open_26_s1 || exit 1
wait_train s8_open_26_s2 || exit 1
echo "[chain] 批 3 评测（S8-open 3 seed best+last）"
bash eval_r6.sh s8open
"$PY" s8_map_stats.py --prefix s8_open_26 --out runs/r2_eval/s8_open_stats.csv

echo "[chain] 消融总台账（五组）"
"$PY" collect_s8_ablation.py
"$PY" s8_ablation_stats.py

echo "[chain] ===== 全部结束：$(date '+%F %T') ====="
