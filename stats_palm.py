"""第 12 轮统计：手心跨人数据集 5 组对照（同 seed 配对）。

输入：
    runs/r2_eval/palm_summary.csv     （collect_palm.py 生成）
    runs/r2_eval/palm_sens.csv        （敏感度检查，可选）
    runs/r2_eval/<dir>/per_image.csv  （逐图 NME，用于逐图胜负）
输出：
    runs/r2_eval/palm_core_table.csv  每组每权重的均值/标准差/Δ/逐 seed 明细
    runs/r2_eval/palm_keypoints.csv   K0~K5 逐点均值与中位数
    runs/r2_eval/palm_winrate.csv     逐图胜负
    runs/r2_eval/palm_pertest.csv     配对 t 检验与 Wilcoxon（逐 seed NME）

对照关系：
    palm_RGB        3 通道纯 RGB 基线
    palm_zero_E120  4 通道但第 4 路全 0 —— 第一轮「通道空转」的判据就是它
    palm_E120       4 通道真实深度（早期融合基线）
    palm_S8_full    5 通道 + DH-CA
    palm_S8_nogen   同结构、生成深度置零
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
GROUPS = ("palm_RGB", "palm_zero_E120", "palm_E120", "palm_S8_full", "palm_S8_nogen")
REFS = ("palm_RGB", "palm_zero_E120", "palm_E120")
# 逐图胜负配对（前者 vs 后者，同一 seed 的 best/last 上比）
PAIRS = (
    ("palm_E120", "palm_RGB"), ("palm_E120", "palm_zero_E120"),
    ("palm_S8_full", "palm_RGB"), ("palm_S8_full", "palm_zero_E120"),
    ("palm_S8_full", "palm_E120"), ("palm_S8_full", "palm_S8_nogen"),
    ("palm_S8_nogen", "palm_E120"),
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
    summary = read_csv(R2_EVAL / "palm_summary.csv")
    if not summary:
        raise SystemExit("缺 runs/r2_eval/palm_summary.csv，先跑 collect_palm.py")

    def pick(group: str, kind: str, seed: int) -> dict | None:
        for r in summary:
            if r["group"] == group and r["kind"] == kind and int(r["seed"]) == seed:
                return r
        return None

    kp_fields = sorted({k for r in summary for k in r if k.startswith("k") and k.endswith("_px")},
                       key=lambda s: int(s[1:-3]))
    seeds_of = {g: sorted({int(r["seed"]) for r in summary if r["group"] == g}) for g in GROUPS}
    common = [s for s in SEEDS if all(s in seeds_of.get(g, []) for g in GROUPS)]

    # ---------------------------------------------------------------- 核心表
    rows = []
    for group in GROUPS:
        for kind in KINDS:
            vals = [float(pick(group, kind, s)["nme"]) for s in seeds_of[group] if pick(group, kind, s)]
            if not vals:
                continue
            mean, std = mean_std(vals)
            first = pick(group, kind, seeds_of[group][0])
            row = {
                "group": group, "kind": kind,
                "n_seed": len(vals),
                "seeds": " ".join(str(s) for s in seeds_of[group]),
                "channels": first["channels"], "surgery": first["surgery"],
                "mean": round(mean, 6), "std": round(std, 6),
                "min": round(min(vals), 6), "max": round(max(vals), 6),
                "span_pct": round((max(vals) - min(vals)) / min(vals) * 100, 2),
                "per_seed": " / ".join(f"{v:.6f}" for v in vals),
                "matched": first["matched"], "total": first["total"],
            }
            for ref in REFS:
                if group == ref or not [s for s in common if pick(ref, kind, s)]:
                    row[f"delta_vs_{ref}_pct"] = ""
                    row[f"wins_vs_{ref}"] = ""
                    row[f"per_seed_delta_vs_{ref}"] = ""
                    continue
                ref_vals = [float(pick(ref, kind, s)["nme"]) for s in common if pick(ref, kind, s)]
                row[f"delta_vs_{ref}_pct"] = round((mean / statistics.fmean(ref_vals) - 1) * 100, 2)
                deltas = [(float(pick(group, kind, s)["nme"]) / float(pick(ref, kind, s)["nme"]) - 1) * 100
                          for s in common if pick(group, kind, s) and pick(ref, kind, s)]
                row[f"wins_vs_{ref}"] = f"{sum(1 for d in deltas if d < 0)}/{len(deltas)}"
                row[f"per_seed_delta_vs_{ref}"] = " ".join(f"{d:+.2f}" for d in deltas)
            rows.append(row)

    # ---------------------------------------------------------------- 逐关键点
    kp_rows = []
    for group in GROUPS:
        for kind in KINDS:
            row = {"group": group, "kind": kind, "n_seed": len(seeds_of[group])}
            for kp in kp_fields:
                key = kp[:-3]
                vals = [float(pick(group, kind, s)[kp]) for s in seeds_of[group]
                        if pick(group, kind, s) and pick(group, kind, s)[kp] != ""]
                row[f"{key}_mean"] = round(statistics.fmean(vals), 4) if vals else ""
                row[f"{key}_median"] = round(statistics.median(vals), 4) if vals else ""
                for ref in ("palm_E120", "palm_zero_E120"):
                    ref_vals = [float(pick(ref, kind, s)[kp]) for s in common
                                if pick(ref, kind, s) and pick(ref, kind, s)[kp] != ""]
                    row[f"{key}_vs_{ref}_pct"] = (
                        round((statistics.fmean(vals) / statistics.fmean(ref_vals) - 1) * 100, 1)
                        if vals and ref_vals else "")
            kp_rows.append(row)

    # ---------------------------------------------------------------- 逐图胜负
    win_rows = []
    for a, b in PAIRS:
        for kind in KINDS:
            win = lose = tie = 0
            for seed in common:
                ra, rb = pick(a, kind, seed), pick(b, kind, seed)
                if not ra or not rb:
                    continue
                pi_a, pi_b = read_per_image(ra["run_dir"]), read_per_image(rb["run_dir"])
                for name, row_a in pi_a.items():
                    row_b = pi_b.get(name)
                    if not row_b:
                        continue
                    va, vb = float(row_a["nme"]), float(row_b["nme"])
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
    for group in ("palm_S8_full", "palm_S8_nogen", "palm_E120"):
        for kind in KINDS:
            for ref in REFS:
                if group == ref:
                    continue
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

    dump("palm_core_table.csv", rows)
    dump("palm_keypoints.csv", kp_rows)
    dump("palm_winrate.csv", win_rows)
    dump("palm_pertest.csv", test_rows)

    print("\n=== 核心表（5 组 × best/last，Δ 对同 3 seed 的参照组）===")
    print(f"{'组':<16}{'权重':<6}{'seed':>5}{'均值':>11}{'标准差':>10}{'跨度%':>8}"
          f"{'ΔvsRGB':>9}{'ΔvsZero':>9}{'ΔvsE120':>10}{'命中':>8}")
    for r in rows:
        print(f"{r['group']:<16}{r['kind']:<6}{r['n_seed']:>5}{r['mean']:>11.6f}{r['std']:>10.6f}"
              f"{r['span_pct']:>8.2f}{str(r.get('delta_vs_palm_RGB_pct','')):>9}"
              f"{str(r.get('delta_vs_palm_zero_E120_pct','')):>9}"
              f"{str(r.get('delta_vs_palm_E120_pct','')):>10}"
              f"{r['matched']}/{r['total']:>4}")

    print("\n=== 逐关键点均值（best，手心 6 点）===")
    for row in kp_rows:
        if row["kind"] != "best":
            continue
        parts = []
        for kp in kp_fields:
            key = kp[:-3]
            mean_value = row.get(key + "_mean", "")
            vs = row.get(f"{key}_vs_palm_E120_pct", "")
            vs_text = "—" if vs == "" else f"{vs:+.1f}%"
            mean_text = "—" if mean_value == "" else f"{mean_value:.2f}"
            parts.append(f"{key.upper()} {mean_text}({vs_text})")
        print(f"  {row['group']:<16} " + " ".join(parts))

    print("\n=== 逐图胜负（3 seed × 100 张 = 300 对）===")
    for r in win_rows:
        print(f"  {r['new_group']:<16} vs {r['ref_group']:<16} {r['kind']:<5} "
              f"{r['img_win']}:{r['img_lose']}（{r['win_rate_pct']}%）")

    print("\n=== 配对检验（n=3 seed）===")
    for r in test_rows:
        print(f"  {r['group']:<16} vs {r['ref']:<16} {r['kind']:<5} "
              f"t={r['t_stat']} p={r['t_p']} wilcoxon p={r['wilcoxon_p']}")

    sens = read_csv(R2_EVAL / "palm_sens.csv")
    if sens:
        print("\n=== 敏感度检查（S8_full 推理期置零）===")
        for r in sens:
            print(f"  {r['run_dir']:<34} nme={float(r['nme']):.6f} 基准 {r['base_nme']} "
                  f"Δ {r['delta_pct']}%  命中 {r['matched']}/{r['total']}")


if __name__ == "__main__":
    main()
