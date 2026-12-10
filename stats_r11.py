"""第 11 轮统计：几何拓扑损失三组 vs 两个对照（同 seed 配对）。

输入：
    runs/r2_eval/r11_geo_summary.csv        （collect_r11.py 生成）
    runs/r2_eval/<dir>/per_image.csv        （逐图 NME，用于逐图胜负）
输出：
    runs/r2_eval/r11_core_table.csv         每组每权重的均值/标准差/Δ/逐 seed 明细
    runs/r2_eval/r11_keypoints.csv          K0~K6 逐点均值与中位数（重点看 K3 / K0 / K2）
    runs/r2_eval/r11_winrate.csv            逐图胜负（新组 vs E120、新组 vs S8-full）
    runs/r2_eval/r11_pertest.csv            配对 t 检验与 Wilcoxon（逐 seed NME）

口径说明：新三组只跑了 seed 0/1/2，和 E120 / S8-full 的对照**只取同样这 3 个 seed**，
         5 seed 的均值另外单独列出来参考（不做检验，避免拿 5 个对 3 个）。
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
SEEDS = (0, 1, 2)
KINDS = ("best", "last")
KP_FIELDS = [f"k{i}_px" for i in range(7)]
KP_NAMES = {0: "K0 虎口", 2: "K2 食指根关节", 3: "K3 手臂侧"}

NEW_GROUPS = ("E120+Geo", "S8+Geo_low", "S8+Geo_high")
# 逐图胜负要比的两两配对（A 是新组，B 是参照组，都在同 seed 的 best/last 上比）
PAIRS = (
    ("E120+Geo", "E120"), ("E120+Geo", "S8-full"),
    ("S8+Geo_low", "E120"), ("S8+Geo_low", "S8-full"),
    ("S8+Geo_high", "S8-full"), ("S8+Geo_high", "E120"),
    ("S8+Geo_low", "E120+Geo"),
)


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_per_image(dirname: str) -> dict[str, dict]:
    """读 per_image.csv，剥掉权重名前缀（best_nme / last_nme → nme）。"""
    rows = read_csv(R2_EVAL / dirname / "per_image.csv")
    if not rows:
        return {}
    prefix = next((c[:-4] for c in rows[0] if c.endswith("_nme")), "")
    out = {}
    for row in rows:
        fixed = {}
        for key, value in row.items():
            if prefix and key.startswith(prefix + "_"):
                key = key[len(prefix) + 1:]
            fixed[key] = value
        out[fixed["image"]] = fixed
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def main() -> None:
    summary = read_csv(R2_EVAL / "r11_geo_summary.csv")
    if not summary:
        raise SystemExit("缺 runs/r2_eval/r11_geo_summary.csv，先跑 collect_r11.py")

    def pick(group: str, kind: str, seed: int) -> dict | None:
        for r in summary:
            if r["group"] == group and r["kind"] == kind and int(r["seed"]) == seed:
                return r
        return None

    groups = ("E120", "S8-full") + NEW_GROUPS
    seeds_of = {g: sorted({int(r["seed"]) for r in summary if r["group"] == g}) for g in groups}
    common = [s for s in SEEDS if s in seeds_of["E120"] and s in seeds_of["S8-full"]]

    # ---------------------------------------------------------------- 核心表
    rows = []
    for group in groups:
        for kind in KINDS:
            vals = [float(pick(group, kind, s)["nme"]) for s in seeds_of[group] if pick(group, kind, s)]
            if not vals:
                continue
            mean, std = mean_std(vals)
            row = {
                "group": group, "kind": kind,
                "n_seed": len(vals),
                "seeds": " ".join(str(s) for s in seeds_of[group]),
                "mean": round(mean, 6), "std": round(std, 6),
                "min": round(min(vals), 6), "max": round(max(vals), 6),
                "span_pct": round((max(vals) - min(vals)) / min(vals) * 100, 2),
                "per_seed": " / ".join(f"{v:.6f}" for v in vals),
                "matched": pick(group, kind, seeds_of[group][0])["matched"],
                "total": pick(group, kind, seeds_of[group][0])["total"],
                "geo_lambda": pick(group, kind, seeds_of[group][0])["geo_lambda"],
                "surgery": pick(group, kind, seeds_of[group][0])["surgery"],
            }
            # Δ 只跟同样这几个 seed 的对照比
            for ref in ("E120", "S8-full"):
                ref_vals = [float(pick(ref, kind, s)["nme"]) for s in common if pick(ref, kind, s)]
                if group == ref or not ref_vals:
                    row[f"delta_vs_{ref}_pct"] = ""
                    row[f"wins_vs_{ref}"] = ""
                    row[f"per_seed_delta_vs_{ref}"] = ""
                    continue
                ref_mean = statistics.fmean(ref_vals)
                row[f"delta_vs_{ref}_pct"] = round((mean / ref_mean - 1) * 100, 2)
                deltas = [(float(pick(group, kind, s)["nme"]) / float(pick(ref, kind, s)["nme"]) - 1) * 100
                          for s in common if pick(group, kind, s) and pick(ref, kind, s)]
                row[f"wins_vs_{ref}"] = f"{sum(1 for d in deltas if d < 0)}/{len(deltas)}"
                row[f"per_seed_delta_vs_{ref}"] = " ".join(f"{d:+.2f}" for d in deltas)
            rows.append(row)

    # ---------------------------------------------------------------- 逐关键点
    kp_rows = []
    for group in groups:
        for kind in KINDS:
            row = {"group": group, "kind": kind, "n_seed": len(seeds_of[group])}
            for kp in KP_FIELDS:
                key = kp[:-3]        # k3_px → k3，列名统一成 k3_mean / k3_median
                vals = [float(pick(group, kind, s)[kp]) for s in seeds_of[group] if pick(group, kind, s)]
                row[f"{key}_mean"] = round(statistics.fmean(vals), 4) if vals else ""
                row[f"{key}_median"] = round(statistics.median(vals), 4) if vals else ""
                ref = [float(pick("E120", kind, s)[kp]) for s in common if pick("E120", kind, s)]
                row[f"{key}_vs_e120_pct"] = (round((statistics.fmean(vals) / statistics.fmean(ref) - 1) * 100, 1)
                                             if vals and ref else "")
                s8 = [float(pick("S8-full", kind, s)[kp]) for s in common if pick("S8-full", kind, s)]
                row[f"{key}_vs_s8_pct"] = (round((statistics.fmean(vals) / statistics.fmean(s8) - 1) * 100, 1)
                                           if vals and s8 else "")
            kp_rows.append(row)

    # ---------------------------------------------------------------- 逐图胜负
    win_rows = []
    for a, b in PAIRS:
        for kind in KINDS:
            win = lose = tie = 0
            for seed in common:
                dir_a = pick(a, kind, seed)
                dir_b = pick(b, kind, seed)
                if not dir_a or not dir_b:
                    continue
                pi_a = read_per_image(dir_a["run_dir"])
                pi_b = read_per_image(dir_b["run_dir"])
                for name, ra in pi_a.items():
                    rb = pi_b.get(name)
                    if not rb:
                        continue
                    va, vb = float(ra["nme"]), float(rb["nme"])
                    if va < vb:
                        win += 1
                    elif va > vb:
                        lose += 1
                    else:
                        tie += 1
            win_rows.append({
                "new_group": a, "ref_group": b, "kind": kind,
                "img_win": win, "img_lose": lose, "img_tie": tie,
                "win_rate_pct": round(win / (win + lose) * 100, 2) if win + lose else "",
            })

    # ---------------------------------------------------------------- 配对检验
    try:
        from scipy import stats as sps
    except Exception:  # noqa: BLE001
        sps = None
    test_rows = []
    for group in NEW_GROUPS:
        for kind in KINDS:
            for ref in ("E120", "S8-full"):
                a = [float(pick(group, kind, s)["nme"]) for s in common if pick(group, kind, s)]
                b = [float(pick(ref, kind, s)["nme"]) for s in common if pick(ref, kind, s)]
                row = {"group": group, "ref": ref, "kind": kind, "n_seed": len(a),
                       "mean": round(statistics.fmean(a), 6) if a else "",
                       "ref_mean": round(statistics.fmean(b), 6) if b else "",
                       "t_stat": "", "t_p": "", "wilcoxon_W": "", "wilcoxon_p": ""}
                if sps and len(a) >= 2 and len(a) == len(b):
                    t_stat, t_p = sps.ttest_rel(a, b)
                    row["t_stat"], row["t_p"] = round(t_stat, 4), round(t_p, 6)
                    if any(x != y for x, y in zip(a, b)):
                        w_stat, w_p = sps.wilcoxon(a, b)
                        row["wilcoxon_W"], row["wilcoxon_p"] = round(w_stat, 3), round(w_p, 6)
                test_rows.append(row)

    # ---------------------------------------------------------------- 落盘 + 打印
    def dump(name: str, data: list[dict]) -> None:
        if not data:
            print(f"[跳过] {name} 没有数据")
            return
        path = R2_EVAL / name
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(data[0].keys()))
            w.writeheader()
            w.writerows(data)
        print(f"落盘 {path.name}  {path.stat().st_size} B  {len(data)} 行")

    dump("r11_core_table.csv", rows)
    dump("r11_keypoints.csv", kp_rows)
    dump("r11_winrate.csv", win_rows)
    dump("r11_pertest.csv", test_rows)

    print("\n=== 核心表（新三组只跟同 3 seed 的对照比）===")
    print(f"{'组':<12}{'权重':<6}{'seed':>5}{'均值':>11}{'标准差':>10}{'跨度%':>8}"
          f"{'ΔvsE120':>10}{'ΔvsS8':>9}{'命中':>8}")
    for r in rows:
        print(f"{r['group']:<12}{r['kind']:<6}{r['n_seed']:>5}{r['mean']:>11.6f}{r['std']:>10.6f}"
              f"{r['span_pct']:>8.2f}{str(r.get('delta_vs_E120_pct','')):>10}"
              f"{str(r.get('delta_vs_S8-full_pct','')):>9}"
              f"{r['matched'] + '/' + r['total']:>8}")

    print("\n=== K3 / K0 / K2 逐点均值（best）===")
    for row in kp_rows:
        if row["kind"] != "best":
            continue
        parts = [f"{KP_NAMES[k]} {row[f'k{k}_mean']:.2f}"
                 f"（vs E120 {row[f'k{k}_vs_e120_pct']:+.1f}%）" for k in (3, 0, 2)]
        print(f"  {row['group']:<12} " + " | ".join(parts))

    print("\n=== 逐图胜负（3 seed × 89 张 = 267 对）===")
    for r in win_rows:
        print(f"  {r['new_group']:<12} vs {r['ref_group']:<9} {r['kind']:<4} "
              f"{r['img_win']}:{r['img_lose']}（{r['win_rate_pct']}%）")

    print("\n=== 配对检验（n=3 seed）===")
    for r in test_rows:
        print(f"  {r['group']:<12} vs {r['ref']:<9} {r['kind']:<4} "
              f"t={r['t_stat']} p={r['t_p']} wilcoxon p={r['wilcoxon_p']}")


if __name__ == "__main__":
    main()
