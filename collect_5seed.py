r"""把 E120 与 S8-full 的 5 个 seed 汇总成一张台账（第 6 轮任务 1/2 的收口）。

输入：runs/r2_eval/<实验目录>/summary.csv（第一行就是数据，utf-8-sig）
      E120  best = e120_26_s{seed}            last = e120_last_26_s{seed}
      S8全  best = s8_dhca_26_s{seed}_best    last = s8_dhca_26_s{seed}_last
输出：runs/r2_eval/s8_5seed.csv

用法：.venv\Scripts\python.exe -X utf8 collect_5seed.py
"""

import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
OUT = R2_EVAL / "s8_5seed.csv"
SEEDS = (0, 1, 2, 3, 4)

# (组名, 结构说明, 四种 dir 模板)
GROUPS = [
    ("E120", "无（4 通道基线）", "e120_26_s{seed}", "e120_last_26_s{seed}"),
    ("S8-full", "DH-CA（幅度 0.25）", "s8_dhca_26_s{seed}_best", "s8_dhca_26_s{seed}_last"),
]

BASE_FIELDS = ["group", "experiment", "model", "seed", "weights", "dataset", "surgery",
               "channels", "nme", "hit", "total", "avg_ms"]
KP_FIELDS = [f"k{i}_px" for i in range(7)]


def read_summary(path: Path):
    """读评测脚本写出的 summary.csv：只有一行数据，返回 dict。"""
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else None


def main():
    rows = []
    missing = []
    for group, surgery, best_tpl, last_tpl in GROUPS:
        for kind, tpl in (("best", best_tpl), ("last", last_tpl)):
            for seed in SEEDS:
                dirname = tpl.format(seed=seed)
                path = R2_EVAL / dirname / "summary.csv"
                if not path.is_file():
                    missing.append(dirname)
                    continue
                row = read_summary(path)
                if not row:
                    missing.append(f"{dirname}（summary.csv 为空）")
                    continue
                out = {
                    "group": group,
                    "experiment": dirname,
                    "model": row.get("model", ""),
                    "seed": seed,
                    "weights": kind,
                    "dataset": "hand_r2",
                    "surgery": surgery,
                    "channels": row.get("channels", ""),
                    "nme": row.get("nme", ""),
                    "hit": row.get("matched", ""),
                    "total": row.get("total", ""),
                    "avg_ms": row.get("avg_ms", ""),
                }
                for kf in KP_FIELDS:
                    out[kf] = row.get(kf, "")
                rows.append(out)
                print(f"[读到] {dirname:26s} NME={float(out['nme']):.6f}  "
                      f"{out['hit']}/{out['total']} 命中")

    if not rows:
        raise SystemExit("一个 summary.csv 都没读到")

    rows.sort(key=lambda r: (r["group"], r["weights"], r["seed"]))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BASE_FIELDS + KP_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("=" * 86)
    print(f"共 {len(rows)} 行 → {OUT}")
    if missing:
        print(f"[缺失] {len(missing)} 个目录还没评测: {', '.join(missing)}")


if __name__ == "__main__":
    main()
