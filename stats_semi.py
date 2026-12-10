r"""第 13 轮统计：半监督伪标签到底有没有用（3 颗配对种子，best/last 分开算）。

输入：
    runs/r2_eval/semi_summary.csv            （collect_semi.py 生成）
    runs/r2_eval/<dir>/per_image.csv         （逐图 NME，用来做逐图胜负与配对检验）
输出：
    runs/r2_eval/semi_core_table.csv         4 组（E120 / S8-full / E120_Semi / S8_Semi）3~5 seed 汇总
    runs/r2_eval/semi_winrate.csv            逐图胜负（同 seed 同图配对）
    runs/r2_eval/semi_pertest.csv            配对 t 与 Wilcoxon（逐图 NME 池化）
    runs/r2_eval/semi_keypoints.csv          K0~K6 均值/中位数（K3 重点看）
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"

KINDS = ("best", "last")
SEMI = {"E120_Semi": ("e120", 3), "S8_Semi": ("s8", 3)}
BASE = {"E120": ("e120", 5), "S8-full": ("s8", 5), "D0": ("e120", 5)}
KP = [f"k{i}_px" for i in range(7)]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read_per_image(dirname: str) -> dict[str, dict]:
    """读 per_image.csv 并剥掉权重名前缀（best_nme → nme）。"""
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
    summary = read_csv(R2_EVAL / "semi_summary.csv")
    if not summary:
        raise SystemExit("缺 runs/r2_eval/semi_summary.csv，先跑 collect_semi.py")

    def pick(group: str, kind: str) -> list[dict]:
        rows = [r for r in summary if r["group"] == group and r["kind"] == kind]
        return sorted(rows, key=lambda r: int(r["seed"]))

    # ------------------------------------------------------------ 核心表
    core_rows = []
    for kind in KINDS:
        base_nme = [float(r["nme"]) for r in pick("E120", kind)]
        for group in ("E120", "S8-full", "E120_Semi", "S8_Semi"):
            rows = pick(group, kind)
            nme = [float(r["nme"]) for r in rows]
            mean, std = mean_std(nme)
            deltas = [(v / b - 1) * 100 for v, b in zip(nme, base_nme)] if len(nme) == len(base_nme) and base_nme else []
            core_rows.append({
                "group": group,
                "kind": kind,
                "n_seed": len(nme),
                "per_seed": " / ".join(f"{v:.6f}" for v in nme),
                "mean": f"{mean:.6f}",
                "std": f"{std:.6f}",
                "min": f"{min(nme):.6f}" if nme else "",
                "max": f"{max(nme):.6f}" if nme else "",
                "span_pct": f"{(max(nme) / min(nme) - 1) * 100:.2f}" if nme else "",
                "delta_vs_E120_pct": f"{[round(d, 2) for d in deltas]}" if deltas else "",
                "delta_vs_E120_mean_pct": f"{(mean / statistics.fmean(base_nme) - 1) * 100:.2f}"
                                          if base_nme and nme else "",
                "matched": " / ".join(str(r["matched"]) for r in rows),
            })
    out = R2_EVAL / "semi_core_table.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(core_rows[0].keys()))
        writer.writeheader()
        writer.writerows(core_rows)

    print("组            权重   均值       标准差     相对E120")
    for row in core_rows:
        print(f"{row['group']:<13} {row['kind']:<6} {row['mean']}  {row['std']}  "
              f"{row['delta_vs_E120_mean_pct']:>7}%")

    # ------------------------------------------------------ 逐图胜负 + 检验
    pairs = [
        ("E120_Semi", "E120"), ("S8_Semi", "S8-full"), ("S8_Semi", "E120_Semi"),
        ("S8_Semi", "E120"), ("E120_Semi", "S8-full"),
    ]

    def dir_of(group: str, seed: int, kind: str) -> str:
        if group == "E120":
            return f"e120_26_s{seed}" if kind == "best" else f"e120_last_26_s{seed}"
        if group == "S8-full":
            return f"s8_dhca_26_s{seed}_{kind}"
        if group == "E120_Semi":
            return f"semi_e120_26_s{seed}_{kind}"
        return f"semi_s8_26_s{seed}_{kind}"

    win_rows, test_rows, kp_rows = [], [], []
    for a_group, b_group in pairs:
        for kind in KINDS:
            a_pool, b_pool = [], []
            win = lose = tie = 0
            for seed in range(3):
                a_pi = read_per_image(dir_of(a_group, seed, kind))
                b_pi = read_per_image(dir_of(b_group, seed, kind))
                for name, arow in a_pi.items():
                    brow = b_pi.get(name)
                    if not brow:
                        continue
                    av, bv = float(arow["nme"]), float(brow["nme"])
                    a_pool.append(av)
                    b_pool.append(bv)
                    if av < bv:
                        win += 1
                    elif av > bv:
                        lose += 1
                    else:
                        tie += 1
            total = win + lose + tie
            win_rows.append({
                "pair": f"{a_group} vs {b_group}", "kind": kind,
                "wins": win, "loses": lose, "ties": tie, "n_pairs": total,
                "win_rate_pct": f"{win / total * 100:.2f}" if total else "",
            })

            if a_pool and len(a_pool) == len(b_pool):
                from scipy import stats
                t_stat, t_p = stats.ttest_rel(a_pool, b_pool)
                try:
                    w_stat, w_p = stats.wilcoxon(a_pool, b_pool)
                except ValueError:
                    w_stat, w_p = float("nan"), float("nan")
                test_rows.append({
                    "pair": f"{a_group} vs {b_group}", "kind": kind, "n_pairs": len(a_pool),
                    "mean_a": f"{statistics.fmean(a_pool):.6f}",
                    "mean_b": f"{statistics.fmean(b_pool):.6f}",
                    "delta_pct": f"{(statistics.fmean(a_pool) / statistics.fmean(b_pool) - 1) * 100:.2f}",
                    "t_stat": f"{t_stat:.6f}", "t_p": f"{t_p:.6f}",
                    "wilcoxon_stat": f"{w_stat:.6f}", "wilcoxon_p": f"{w_p:.6f}",
                })

            a_kp = {i: [] for i in range(7)}
            b_kp = {i: [] for i in range(7)}
            for seed in range(3):
                a_pi = read_per_image(dir_of(a_group, seed, kind))
                b_pi = read_per_image(dir_of(b_group, seed, kind))
                for name, arow in a_pi.items():
                    brow = b_pi.get(name)
                    if not brow:
                        continue
                    for i in range(7):
                        a_kp[i].append(float(arow[f"k{i}_px"]))
                        b_kp[i].append(float(brow[f"k{i}_px"]))
            for i in range(7):
                if not a_kp[i]:
                    continue
                kp_rows.append({
                    "pair": f"{a_group} vs {b_group}", "kind": kind, "keypoint": f"K{i}",
                    "a_mean": f"{statistics.fmean(a_kp[i]):.4f}",
                    "a_median": f"{statistics.median(a_kp[i]):.4f}",
                    "b_mean": f"{statistics.fmean(b_kp[i]):.4f}" if b_kp[i] else "",
                    "b_median": f"{statistics.median(b_kp[i]):.4f}" if b_kp[i] else "",
                    "delta_mean_pct": f"{(statistics.fmean(a_kp[i]) / statistics.fmean(b_kp[i]) - 1) * 100:.2f}"
                                      if b_kp[i] else "",
                })

    for path, rows in ((R2_EVAL / "semi_winrate.csv", win_rows),
                       (R2_EVAL / "semi_pertest.csv", test_rows),
                       (R2_EVAL / "semi_keypoints.csv", kp_rows)):
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"写入 {path.name}：{len(rows)} 行")

    # 伪标签门控表的分位数：文档里写的 P10~P90 和「取前 60% 的实际阈值」必须能在 CSV 里查到，
    # 所以把分位数单独落一张表，而不是只在终端打印
    gate_rows = [r for r in read_csv(R2_EVAL / "semi_pseudo_stats.csv") if r.get("gate1") == "1"]
    sigmas = sorted(float(r["sigma_mean"]) for r in gate_rows)
    per_rows = []
    if sigmas:
        def pct(p: float) -> float:
            """线性插值分位数（和 make_semi_pseudo.py 里选的阈值算法一致）。"""
            pos = (len(sigmas) - 1) * p / 100.0
            lo, hi = int(pos), min(int(pos) + 1, len(sigmas) - 1)
            return sigmas[lo] + (sigmas[hi] - sigmas[lo]) * (pos - lo)

        selected = sum(1 for r in read_csv(R2_EVAL / "semi_pseudo_stats.csv")
                       if r.get("selected") == "1")
        per_rows = [{
            "n_total": len(read_csv(R2_EVAL / "semi_pseudo_stats.csv")),
            "n_gate1": len(gate_rows), "n_selected": selected,
            "p10": f"{pct(10):.5f}", "p25": f"{pct(25):.5f}", "p50": f"{pct(50):.5f}",
            "p60": f"{pct(60):.5f}", "p75": f"{pct(75):.5f}", "p90": f"{pct(90):.5f}",
            "threshold_used": f"{pct(60):.5f}",
        }]
        path = R2_EVAL / "semi_pseudo_percentiles.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(per_rows[0].keys()))
            writer.writeheader()
            writer.writerows(per_rows)
        print(f"写入 {path.name}：{len(per_rows)} 行  （P60={per_rows[0]['p60']}）")

    print("\n逐图胜负（同 seed 同图配对）")
    for row in win_rows:
        print(f"  {row['pair']:<26} {row['kind']:<5} {row['wins']}:{row['loses']}"
              f"（{row['win_rate_pct']}%）")
    print("\n配对检验")
    for row in test_rows:
        print(f"  {row['pair']:<26} {row['kind']:<5} Δ{row['delta_pct']:>7}%  "
              f"t_p={row['t_p']}  wilcoxon_p={row['wilcoxon_p']}")


if __name__ == "__main__":
    main()
