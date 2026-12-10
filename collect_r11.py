"""第 11 轮：几何拓扑损失 3 组 × 3 seed × {best,last} + 两个对照组的汇总表。

输入（每个目录一个 summary.csv，第一行就是数据，utf-8-sig）：
  runs/r2_eval/r11_e120_geo_s<seed>_<best|last>/        本轮：E120 结构 + 温和档几何项（4 通道）
  runs/r2_eval/r11_s8_geo_low_s<seed>_<best|last>/      本轮：S8 结构 + 同一温和档 λ（5 通道）
  runs/r2_eval/r11_s8_geo_high_s<seed>_<best|last>/     本轮：S8 结构 + 3.51 倍 λ
  runs/r2_eval/e120_26_s<seed>/                         对照：第 6 轮 E120（5 seed，best）
  runs/r2_eval/e120_last_26_s<seed>/                    对照：第 6 轮 E120（5 seed，last）
  runs/r2_eval/s8_dhca_26_s<seed>_best/                 对照：第 6 轮 S8-full（5 seed，best）
  runs/r2_eval/s8_dhca_26_s<seed>_last/                 对照：第 6 轮 S8-full（5 seed，last）

输出：runs/r2_eval/r11_geo_summary.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
OUT = R2_EVAL / "r11_geo_summary.csv"

NEW_ARMS = (
    ("e120_geo",  "r11_e120_geo",    "E120+Geo",     0.69, "none"),
    ("s8_geo_low", "r11_s8_geo_low",  "S8+Geo_low",   0.69, "s8_dh_ca"),
    ("s8_geo_high", "r11_s8_geo_high", "S8+Geo_high", 2.42, "s8_dh_ca"),
)
KINDS = ("best", "last")
KP_FIELDS = [f"k{i}_px" for i in range(7)]
BASE_FIELDS = ["group", "arm", "seed", "kind", "run_dir", "weights", "dataset",
               "surgery", "geo_lambda", "nme", "matched", "total", "match_rate", "avg_ms"]


def read_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else None


def make_row(group: str, arm: str, seed: int, kind: str, dirname: str,
             surgery: str, geo_lambda: float, summary: dict) -> dict:
    row = {
        "group": group,
        "arm": arm,
        "seed": seed,
        "kind": kind,
        "run_dir": dirname,
        "weights": summary.get("model", kind),
        "dataset": "hand_r2",
        "surgery": surgery,
        "geo_lambda": geo_lambda,
        "nme": round(float(summary["nme"]), 6),
        "matched": int(float(summary["matched"])),
        "total": int(float(summary["total"])),
        "match_rate": round(float(summary["match_rate"]), 4),
        "avg_ms": round(float(summary["avg_ms"]), 2),
    }
    for kp in KP_FIELDS:
        row[kp] = round(float(summary[kp]), 4)
    return row


def main() -> None:
    rows, missing = [], []

    # 本轮三组：seed 0~2
    for arm, prefix, label, lam, surgery in NEW_ARMS:
        for seed in (0, 1, 2):
            for kind in KINDS:
                dirname = f"{prefix}_s{seed}_{kind}"
                summary = read_summary(R2_EVAL / dirname / "summary.csv")
                if summary is None:
                    missing.append(dirname)
                    continue
                rows.append(make_row(label, arm, seed, kind, dirname, surgery, lam, summary))

    # 两个对照组：第 6 轮的 5 seed（best/last 目录名不同）
    for seed in range(5):
        for kind, dirname in (
            ("best", f"e120_26_s{seed}"),
            ("last", f"e120_last_26_s{seed}"),
            ("best", f"s8_dhca_26_s{seed}_best"),
            ("last", f"s8_dhca_26_s{seed}_last"),
        ):
            label = "E120" if dirname.startswith("e120") else "S8-full"
            surgery = "none" if dirname.startswith("e120") else "s8_dh_ca"
            summary = read_summary(R2_EVAL / dirname / "summary.csv")
            if summary is None:
                missing.append(dirname)
                continue
            rows.append(make_row(label, label.lower().replace("-", "_"), seed, kind,
                                 dirname, surgery, 0.0, summary))

    if not rows:
        raise SystemExit("一个 summary.csv 都没读到")
    if missing:
        print(f"[警告] 缺 {len(missing)} 个：{', '.join(missing[:8])}"
              f"{' …' if len(missing) > 8 else ''}")

    fields = BASE_FIELDS + KP_FIELDS
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"写出 {OUT.relative_to(REPO)}：{len(rows)} 行")
    for label in ("E120", "S8-full", "E120+Geo", "S8+Geo_low", "S8+Geo_high"):
        sub = [r for r in rows if r["group"] == label]
        if not sub:
            continue
        for kind in KINDS:
            vals = [r["nme"] for r in sub if r["kind"] == kind]
            hits = {r["matched"] for r in sub if r["kind"] == kind}
            if vals:
                mean = sum(vals) / len(vals)
                print(f"  {label:<11} {kind:<4} n={len(vals)} 均值 {mean:.6f} "
                      f"范围 {min(vals):.6f}~{max(vals):.6f} 命中 {sorted(hits)}")


if __name__ == "__main__":
    main()
