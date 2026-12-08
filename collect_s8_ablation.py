r"""把 S8 消融各组的评测结果汇总成一张表（第 5 轮）。

输入：`runs/r2_eval/<实验名>/summary.csv`（eval_s8.py 的产物，每目录一行）
输出：`runs/r2_eval/s8_ablation.csv`（列与 s8_eval.csv 对齐，另加 group 与 k0~k6）

四组（第 6 轮追加第五组）：
    E120      e120_26_s{i}          —— 4 通道基线（不含 S8 结构）
    S8-full   s8_dhca_26_s{i}       —— 第 4 轮已跑完的原版 S8（门控幅度 0.25）
    S8-id     s8_id_26_s{i}         —— 消融 A：调制关掉（scale≡1）
    S8-nogen  s8_nogen_26_s{i}      —— 消融 B：先验里生成深度置零
    S8-open   s8_open_26_s{i}       —— 消融 C：门控幅度放开到 1.0、alpha 初值 0.25

没跑完的目录会被跳过并打印出来（可以边跑边汇总）。

用法：
    .venv\Scripts\python.exe collect_s8_ablation.py
"""

import csv
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
OUT_CSV = R2_EVAL / "s8_ablation.csv"

GROUPS = [
    ("E120", "e120", "4ch-baseline"),
    ("S8-full", "s8_dhca", "s8_dh_ca"),
    ("S8-id", "s8_id", "s8_dh_ca"),
    ("S8-nogen", "s8_nogen", "s8_dh_ca"),
    ("S8-open", "s8_open", "s8_dh_ca"),
]
# 每个 (组, 权重) 对应的评测目录模板（沿用各轮既有命名，不改名不重跑）
DIRS = {
    ("E120", "best"): ("e120_26_s{seed}", "best"),
    ("E120", "last"): ("e120_last_26_s{seed}", "last"),
    ("S8-full", "best"): ("s8_dhca_26_s{seed}_best", "best"),
    ("S8-full", "last"): ("s8_dhca_26_s{seed}_last", "last"),
    ("S8-id", "best"): ("s8_id_26_s{seed}_best", "best"),
    ("S8-id", "last"): ("s8_id_26_s{seed}_last", "last"),
    ("S8-nogen", "best"): ("s8_nogen_26_s{seed}_best", "best"),
    ("S8-nogen", "last"): ("s8_nogen_26_s{seed}_last", "last"),
    ("S8-open", "best"): ("s8_open_26_s{seed}_best", "best"),
    ("S8-open", "last"): ("s8_open_26_s{seed}_last", "last"),
}
WEIGHT_KINDS = ("best", "last")
HEADER_HINT = "model,channels"


def read_summary(path: Path):
    """读 eval_s8.py 的 summary.csv（utf-8-sig，第一行就是数据）。"""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    return rows[0]


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    collected = []
    missing = []

    for group, tag, surgery in GROUPS:
        for seed in (0, 1, 2):
            for kind in WEIGHT_KINDS:
                template, _prefix = DIRS[(group, kind)]
                dirname = template.format(seed=seed)
                path = R2_EVAL / dirname / "summary.csv"
                if not path.is_file():
                    missing.append(dirname)
                    continue
                row = read_summary(path)
                if row is None:
                    missing.append(f"{dirname}（summary.csv 为空）")
                    continue
                entry = {
                    "group": group,
                    "experiment": dirname,
                    "model": row.get("model", ""),
                    "seed": seed,
                    "weights": kind,
                    "dataset": "hand_r2 test(s5, 89帧)",
                    "surgery": surgery,
                    "channels": row.get("channels", ""),
                    "nme": row.get("nme", ""),
                    "hit": row.get("matched", ""),
                    "total": row.get("total", ""),
                    "avg_ms": row.get("avg_ms", ""),
                }
                for k in range(7):
                    entry[f"k{k}_px"] = row.get(f"k{k}_px", "")
                collected.append(entry)

    if not collected:
        raise SystemExit("一个 summary.csv 都没找到")

    fields = (["group", "experiment", "model", "seed", "weights", "dataset", "surgery",
               "channels", "nme", "hit", "total", "avg_ms"] + [f"k{k}_px" for k in range(7)])
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(collected)

    print(f"已汇总 {len(collected)} 行 -> {OUT_CSV}")
    for entry in collected:
        print(f"  {entry['group']:9s} seed{entry['seed']} {entry['weights']:4s} "
              f"NME={float(entry['nme']):.6f} {entry['hit']}/{entry['total']}")
    if missing:
        print(f"\n尚未完成（{len(missing)} 个）: " + ", ".join(missing))


if __name__ == "__main__":
    main()
