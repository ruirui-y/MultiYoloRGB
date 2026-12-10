r"""第 13 轮汇总：把半监督 6 组（12 个权重）与 5-seed 基线汇成一张总表。

输入：runs/r2_eval/<dir>/summary.csv
      semi_e120_26_s{0,1,2}_{best,last}      ← 半监督 4 通道
      semi_s8_26_s{0,1,2}_{best,last}        ← 半监督 5 通道 + DH-CA
      e120_26_s{0..4} / e120_last_26_s{0..4} ← 第 5/6 轮 5-seed 基线
      s8_dhca_26_s{0..4}_{best,last}         ← 第 5/6 轮 S8-full 5-seed
输出：runs/r2_eval/semi_summary.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"

# (group, method, seed, kind, 目录名)
def build_jobs() -> list[tuple[str, str, int, str, str]]:
    jobs = []
    for seed in (0, 1, 2):
        for kind in ("best", "last"):
            jobs.append(("E120_Semi", "e120", seed, kind, f"semi_e120_26_s{seed}_{kind}"))
            jobs.append(("S8_Semi", "s8", seed, kind, f"semi_s8_26_s{seed}_{kind}"))
    for seed in range(5):
        jobs.append(("E120", "e120", seed, "best", f"e120_26_s{seed}"))
        jobs.append(("E120", "e120", seed, "last", f"e120_last_26_s{seed}"))
        jobs.append(("S8-full", "s8", seed, "best", f"s8_dhca_26_s{seed}_best"))
        jobs.append(("S8-full", "s8", seed, "last", f"s8_dhca_26_s{seed}_last"))
    return jobs


def read_summary(dirname: str) -> dict:
    path = R2_EVAL / dirname / "summary.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    return rows[0] if rows else {}


def main() -> None:
    out_rows, missing = [], []
    for group, method, seed, kind, dirname in build_jobs():
        row = read_summary(dirname)
        if not row:
            missing.append(dirname)
            continue
        out_rows.append({
            "group": group,
            "method": method,
            "seed": seed,
            "kind": kind,
            "dirname": dirname,
            "nme": row.get("nme", ""),
            "matched": row.get("matched", ""),
            "total": row.get("total", ""),
            "avg_ms": row.get("avg_ms", ""),
            **{f"k{i}_px": row.get(f"k{i}_px", "") for i in range(7)},
        })

    out_csv = R2_EVAL / "semi_summary.csv"
    cols = ["group", "method", "seed", "kind", "dirname", "nme", "matched", "total",
            "avg_ms"] + [f"k{i}_px" for i in range(7)]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"写入 {out_csv}：{len(out_rows)} 行")
    for group in ("E120", "S8-full", "E120_Semi", "S8_Semi"):
        rows = [r for r in out_rows if r["group"] == group]
        print(f"  {group}: {len(rows)} 行")
    if missing:
        print(f"缺 summary.csv 的目录 {len(missing)} 个：" + ", ".join(missing))


if __name__ == "__main__":
    main()
