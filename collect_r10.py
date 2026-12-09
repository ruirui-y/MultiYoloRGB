"""第 10 轮：把 4 组 × 3 seed × {best,last} 的评测结果收成一张汇总表。

输入：runs/r2_eval/r10_<骨干>_<方法>_s<seed>_<best|last>/summary.csv（第一行就是数据，utf-8-sig）
输出：runs/r2_eval/r10_summary.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
OUT = R2_EVAL / "r10_summary.csv"

BACKBONES = ("v8", "v11")
METHODS = ("e120", "s8")
SEEDS = (0, 1, 2)
KINDS = ("best", "last")
KP_FIELDS = [f"k{i}_px" for i in range(7)]
BASE_FIELDS = ["group", "backbone", "method", "seed", "kind", "run_dir", "weights",
               "dataset", "surgery", "nme", "matched", "total", "match_rate", "avg_ms"]


def read_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else None


def main() -> None:
    rows, missing = [], []
    for backbone in BACKBONES:
        for method in METHODS:
            for seed in SEEDS:
                for kind in KINDS:
                    dirname = f"r10_{backbone}_{method}_s{seed}_{kind}"
                    summary = read_summary(R2_EVAL / dirname / "summary.csv")
                    if summary is None:
                        missing.append(dirname)
                        continue
                    row = {
                        "group": f"{backbone}_{'E120' if method == 'e120' else 'S8'}",
                        "backbone": backbone,
                        "method": method,
                        "seed": seed,
                        "kind": kind,
                        "run_dir": dirname,
                        "weights": summary.get("model", kind),
                        "dataset": "hand_r2",
                        "surgery": "none" if method == "e120" else "s8_dh_ca",
                        "nme": round(float(summary["nme"]), 6),
                        "matched": int(float(summary["matched"])),
                        "total": int(float(summary["total"])),
                        "match_rate": round(float(summary["match_rate"]), 4),
                        "avg_ms": round(float(summary["avg_ms"]), 2),
                    }
                    for kp in KP_FIELDS:
                        row[kp] = round(float(summary[kp]), 4)
                    rows.append(row)

    if not rows:
        raise SystemExit("一个 summary.csv 都没读到")
    if missing:
        print(f"[警告] 缺 {len(missing)} 个：{', '.join(missing[:6])}{' …' if len(missing) > 6 else ''}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=BASE_FIELDS + KP_FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"{'组':<10}{'seed':<6}{'权重':<6}{'NME':>10}{'命中':>8}")
    for r in sorted(rows, key=lambda x: (x["group"], x["seed"], x["kind"])):
        print(f"{r['group']:<10}{r['seed']:<6}{r['kind']:<6}{r['nme']:>10.6f}"
              f"{r['matched']:>5}/{r['total']:<3}")
    print(f"\n共 {len(rows)} 行 → {OUT}  {OUT.stat().st_size} B")


if __name__ == "__main__":
    main()
