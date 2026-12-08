"""第 6 轮文档整理：把全项目核心实验按同一口径汇总成一张表。

读 runs/r2_eval/<条件>/summary.csv + per_image.csv，输出：
  group / best 3-seed 均值±样本标准差 / last 均值±标准差 / best 的 K3 中位像素误差
落盘 runs/r2_eval/round6_core_table.csv，屏幕打印同样内容。

只读，不训练、不改任何既有文件。
"""

import csv
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
EVAL = REPO / "runs" / "r2_eval"
OUT = EVAL / "round6_core_table.csv"

# 组名 → (best 目录模板, last 目录模板, 说明)
GROUPS = [
    ("D0", "base_26_s{seed}", None, "原生 npy 基准，patience 20"),
    ("E120", "e120_26_s{seed}", "e120_last_26_s{seed}", "基准数据，patience 拉到 120"),
    ("E120_C5", "e120_c5_26_s{seed}", "e120_c5_last_26_s{seed}", "C5 融合数据，结构不变"),
    ("E120_RGBHSV", "e120_rgbhsv_26_s{seed}", "e120_rgbhsv_last_26_s{seed}", "RGB-only + HSV 解码（已淘汰）"),
    ("S5", "s5_26_s{seed}", None, "4 通道缩放，数学等价对照组"),
    ("S6", "s6_26_s{seed}", None, "零门控支路"),
    ("S7", "s7_s{seed}_best", "s7_s{seed}_last", "HMA-DDF：5 通道 + 层 16/19 深度掩码融合"),
    ("S8-full", "s8_dhca_26_s{seed}_best", "s8_dhca_26_s{seed}_last", "DH-CA：5 通道 + 洞掩码坐标注意力"),
    ("S8-id", "s8_id_26_s{seed}_best", "s8_id_26_s{seed}_last", "同上但调制关掉（scale≡1）"),
    ("S8-nogen", "s8_nogen_26_s{seed}_best", "s8_nogen_26_s{seed}_last", "同上但生成深度置零"),
    ("S8-open", "s8_open_26_s{seed}_best", "s8_open_26_s{seed}_last", "同上但幅度上限 0.25 → 1.0（第 6 轮）"),
]
SEEDS = (0, 1, 2)

# 第 6 轮补 seed：这两组的 best 已经跑到 5 个 seed，单独记一列（口径与 3-seed 列不同，不许混比）
FIVE_SEED_CSV = EVAL / "s8_5seed.csv"


def read_five_seed() -> dict[str, tuple[float, float]]:
    """读 5-seed 汇总表，返回 {组名: (best 均值, best 样本标准差)}（只有补过 seed 的组有）。"""
    if not FIVE_SEED_CSV.exists():
        return {}
    grouped: dict[str, list[float]] = {}
    with FIVE_SEED_CSV.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if row["weights"] != "best":
                continue
            grouped.setdefault(row["group"], []).append(float(row["nme"]))
    out: dict[str, tuple[float, float]] = {}
    for group, values in grouped.items():
        if len(values) >= 4:  # 3 个 seed 的组不进这一列，避免和 3-seed 口径混在一起
            mean, std = stats_of(values)
            out[group] = (round(mean, 6), round(std, 6))
    return out


def read_summary(cond: str) -> dict | None:
    """读某个条件的 summary.csv（首行即数据，带 BOM）。"""
    path = EVAL / cond / "summary.csv"
    if not path.exists():
        return None
    with path.open(encoding="utf-8-sig", newline="") as fh:
        row = next(csv.DictReader(fh))
    return {
        "nme": float(row["nme"]),
        "matched": int(row["matched"]),
        "total": int(row["total"]),
    }


def read_k3(cond: str) -> list[float]:
    """读某条件 per_image.csv，返回逐图 K3 像素误差（口径与 docs/01 的「K3 平均像素误差」一致）。"""
    path = EVAL / cond / "per_image.csv"
    if not path.exists():
        return []
    vals = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            for key in row:
                if key.endswith("_k3_px") and row[key] not in ("", None):
                    vals.append(float(row[key]))
    return vals


def collect(template: str | None) -> tuple[list[float], list[int], list[int], list[float]]:
    """按模板收集 3 个 seed 的 NME / 命中 / 总数 / K3。"""
    nmes, hits, totals, k3s = [], [], [], []
    if template is None:
        return nmes, hits, totals, k3s
    for seed in SEEDS:
        cond = template.format(seed=seed)
        info = read_summary(cond)
        if info is None:
            continue
        nmes.append(info["nme"])
        hits.append(info["matched"])
        totals.append(info["total"])
        k3s.extend(read_k3(cond))
    return nmes, hits, totals, k3s


def stats_of(values: list[float]) -> tuple[float, float]:
    """均值 + 样本标准差（n−1，与既有文档一致）。"""
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.mean(values), statistics.stdev(values)


def main() -> None:
    rows = []
    five = read_five_seed()
    print(f"{'组':<12}{'best 3seed 均值':>16}{'std':>10}   {'last 均值':>10}{'std':>10}   "
          f"{"K3(best)均值":>12}  {'命中':>7}  best 5seed")
    for name, best_tpl, last_tpl, note in GROUPS:
        b, bh, bt, bk = collect(best_tpl)
        l, lh, lt, _ = collect(last_tpl)
        b_mean, b_std = stats_of(b)
        l_mean, l_std = stats_of(l)
        k3 = statistics.mean(bk) if bk else None
        rows.append({
            "group": name,
            "best_mean": None if not b else round(b_mean, 6),
            "best_std": None if not b else round(b_std, 6),
            "best_seeds": "/".join(f"{v:.6f}" for v in b),
            "last_mean": None if not l else round(l_mean, 6),
            "last_std": None if not l else round(l_std, 6),
            "last_seeds": "/".join(f"{v:.6f}" for v in l),
            "k3_mean_px": None if k3 is None else round(k3, 3),
            "hits": f"{bh[0]}/{bt[0]}" if bh else "—",
            "best5_mean": five.get(name, (None, None))[0],
            "best5_std": five.get(name, (None, None))[1],
            "note": note,
        })
        five_txt = "—" if name not in five else f"{five[name][0]:.6f} ± {five[name][1]:.6f}"
        print(f"{name:<12}{b_mean:>16.6f}{b_std:>10.6f}   {l_mean:>10.6f}{l_std:>10.6f}   "
              f"{(f'{k3:.2f}' if k3 else '—'):>8}  {rows[-1]['hits']:>7}  {five_txt}")

    with OUT.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n写好了：{OUT}（{len(rows)} 行）")


if __name__ == "__main__":
    main()
