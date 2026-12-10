"""第 12 轮：手心跨人数据集 5 组 × 3 seed × {best,last} 汇总表 + 敏感度检查表。

输入（每个目录一个 summary.csv，第一行就是数据，utf-8-sig）：
  runs/r2_eval/palm_RGB_s<seed>_<best|last>/          3 通道纯 RGB 基线
  runs/r2_eval/palm_zero_E120_s<seed>_<best|last>/    4 通道但第 4 路全 0（空转对照基准）
  runs/r2_eval/palm_E120_s<seed>_<best|last>/         4 通道真实深度（早期融合基线）
  runs/r2_eval/palm_S8_full_s<seed>_<best|last>/      5 通道 + DH-CA
  runs/r2_eval/palm_S8_nogen_s<seed>_<best|last>/     5 通道 + DH-CA，但生成深度置零
  runs/r2_eval/palm_S8_full_s<seed>_<best|last>_zeroreal/  敏感度：推理时实采深度置零
  runs/r2_eval/palm_S8_full_s<seed>_<best|last>_zerogen/   敏感度：推理时生成深度置零

输出：
  runs/r2_eval/palm_summary.csv     5 组 × 3 seed × 2 权重
  runs/r2_eval/palm_sens.csv        敏感度检查（实采置零 / 生成置零）
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
OUT = R2_EVAL / "palm_summary.csv"
OUT_SENS = R2_EVAL / "palm_sens.csv"

SEEDS = (0, 1, 2)
KINDS = ("best", "last")
# (组名, 目录前缀, 输入通道, 结构)
ARMS = (
    ("palm_RGB",       "palm_RGB_s",       3, "none"),
    ("palm_zero_E120", "palm_zero_E120_s", 4, "none"),
    ("palm_E120",      "palm_E120_s",      4, "none"),
    ("palm_S8_full",   "palm_S8_full_s",   5, "s8_dh_ca"),
    ("palm_S8_nogen",  "palm_S8_nogen_s",  5, "s8_dh_ca"),
)
SENS_MODES = ("zeroreal", "zerogen")
BASE_FIELDS = ["group", "seed", "kind", "run_dir", "weights", "dataset", "channels",
               "surgery", "nme", "matched", "total", "match_rate", "avg_ms"]


def read_summary(path: Path) -> dict | None:
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else None


def kp_fields(summary: dict) -> list[str]:
    """按 summary.csv 里真实存在的 k?_px 列返回，手心是 k0~k5（6 点）。"""
    keys = [k for k in summary if k.startswith("k") and k.endswith("_px")]
    return sorted(keys, key=lambda s: int(s[1:-3]))


def make_row(group: str, seed: int, kind: str, dirname: str, channels: int,
             surgery: str, summary: dict, kps: list[str]) -> dict:
    row = {
        "group": group,
        "seed": seed,
        "kind": kind,
        "run_dir": dirname,
        "weights": summary.get("model", kind),
        "dataset": "palm_dataset",
        "channels": channels,
        "surgery": surgery,
        "nme": round(float(summary["nme"]), 6),
        "matched": int(float(summary["matched"])),
        "total": int(float(summary["total"])),
        "match_rate": round(float(summary["match_rate"]), 4),
        "avg_ms": round(float(summary["avg_ms"]), 2),
    }
    for kp in kps:
        value = summary.get(kp, "")
        row[kp] = "" if value in ("", None) else round(float(value), 4)
    return row


def main() -> None:
    rows, missing, kps = [], [], []

    for group, prefix, channels, surgery in ARMS:
        for seed in SEEDS:
            for kind in KINDS:
                dirname = f"{prefix}{seed}_{kind}"
                summary = read_summary(R2_EVAL / dirname / "summary.csv")
                if summary is None:
                    missing.append(dirname)
                    continue
                if not kps:
                    kps = kp_fields(summary)
                rows.append(make_row(group, seed, kind, dirname, channels, surgery, summary, kps))

    if not rows:
        raise SystemExit("一个 summary.csv 都没读到")

    # 敏感度检查
    sens_rows = []
    for seed in SEEDS:
        for kind in KINDS:
            base = read_summary(R2_EVAL / f"palm_S8_full_s{seed}_{kind}" / "summary.csv")
            for mode in SENS_MODES:
                dirname = f"palm_S8_full_s{seed}_{kind}_{mode}"
                summary = read_summary(R2_EVAL / dirname / "summary.csv")
                if summary is None:
                    missing.append(dirname)
                    continue
                row = make_row("palm_S8_full", seed, kind, dirname, 5, "s8_dh_ca", summary, kps)
                row["mode"] = mode
                row["base_nme"] = "" if base is None else round(float(base["nme"]), 6)
                row["delta_pct"] = ("" if base is None
                                    else round((float(summary["nme"]) / float(base["nme"]) - 1) * 100, 2))
                sens_rows.append(row)

    if missing:
        print(f"[警告] 缺 {len(missing)} 个：{', '.join(missing[:8])}"
              f"{' …' if len(missing) > 8 else ''}")

    fields = BASE_FIELDS + kps
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    print(f"写出 {OUT.relative_to(REPO)}：{len(rows)} 行（关键点列 {kps}）")
    for group, *_ in ARMS:
        sub = [r for r in rows if r["group"] == group]
        if not sub:
            continue
        for kind in KINDS:
            vals = [r["nme"] for r in sub if r["kind"] == kind]
            hits = {f"{r['matched']}/{r['total']}" for r in sub if r["kind"] == kind}
            if vals:
                mean = sum(vals) / len(vals)
                print(f"  {group:<15} {kind:<5} n={len(vals)} 均值 {mean:.6f} "
                      f"范围 {min(vals):.6f}~{max(vals):.6f} 命中 {sorted(hits)}")

    if sens_rows:
        with OUT_SENS.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sens_rows[0].keys()))
            w.writeheader()
            w.writerows(sens_rows)
        print(f"写出 {OUT_SENS.relative_to(REPO)}：{len(sens_rows)} 行")
        for r in sens_rows:
            print(f"  {r['run_dir']:<34} nme={r['nme']:.6f} 基准 {r['base_nme']} "
                  f"Δ {r['delta_pct']}%  命中 {r['matched']}/{r['total']}")


if __name__ == "__main__":
    main()
