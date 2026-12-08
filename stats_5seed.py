r"""E120（4 通道基线）vs S8-full 的 5-seed 统计检验（第 6 轮任务 2 的收口）。

做什么：
    1. 逐 seed 列 NME，算 5-seed 均值与样本标准差（ddof=1）、组内跨度。
    2. 配对检验：同一个 seed 的两个模型是一对 → 配对 t 检验 + Wilcoxon 符号秩检验
       （n=5，Wilcoxon 最小可能 p = 0.0625，看它是否触底）。
    3. 逐图胜率：同 seed 同图比 NME，谁小谁赢；再合计 5×89 = 445 张。
    4. 逐点 K0~K6：用两张 per_image.csv 的 k*_px 列按图配对求中位误差。

输出：
    runs/r2_eval/s8_5seed_stats.csv   每个 seed 一行的配对结果
    runs/r2_eval/s8_5seed_pertest.csv 两组 × (best/last) 的聚合检验结论

用法：.venv\Scripts\python.exe -X utf8 stats_5seed.py
"""

import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
SEEDS = (0, 1, 2, 3, 4)
KP = [f"k{i}_px" for i in range(7)]

DIRS = {
    ("E120", "best"): "e120_26_s{seed}",
    ("E120", "last"): "e120_last_26_s{seed}",
    ("S8-full", "best"): "s8_dhca_26_s{seed}_best",
    ("S8-full", "last"): "s8_dhca_26_s{seed}_last",
}


def read_summary(name: str) -> dict | None:
    path = R2_EVAL / name / "summary.csv"
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    return rows[0] if rows else None


def read_per_image(name: str) -> dict[str, dict]:
    """读 per_image.csv，返回 {图像名: 各列}。

    列前缀要看这个目录评的是哪个权重：best 目录里是 best_nme，last 目录里是
    last_nme。这里统一剥掉前缀，调用处一律用 nme / k3_px 这样的短键。
    """
    path = R2_EVAL / name / "per_image.csv"
    if not path.is_file():
        return {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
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


def main():
    # ---------- 1. 逐 seed 明细 ----------
    print("=" * 100)
    print("一、逐 seed 明细（同一套 s5 测试集 89 帧，全部命中才计）")
    print(f"{'组':<9}{'权重':<6}{'seed':<6}{'NME':>11}{'命中':>8}{'avg_ms':>10}")
    detail = {}
    for (group, kind), tpl in DIRS.items():
        for seed in SEEDS:
            row = read_summary(tpl.format(seed=seed))
            if row is None:
                print(f"{group:<9}{kind:<6}{seed:<6}{'缺失':>11}")
                continue
            nme = float(row["nme"])
            detail[(group, kind, seed)] = nme
            print(f"{group:<9}{kind:<6}{seed:<6}{nme:>11.6f}"
                  f"{row['matched'] + '/' + row['total']:>8}{float(row['avg_ms']):>10.1f}")

    # ---------- 2. 聚合 + 配对检验 ----------
    print("=" * 100)
    print("二、5-seed 聚合与配对检验")
    agg_rows, test_rows = [], []
    for kind in ("best", "last"):
        a = np.array([detail[("E120", kind, s)] for s in SEEDS if ("E120", kind, s) in detail])
        b = np.array([detail[("S8-full", kind, s)] for s in SEEDS if ("S8-full", kind, s) in detail])
        if len(a) < 2 or len(a) != len(b):
            print(f"[跳过] {kind}: 数据不齐")
            continue
        diff = b - a
        t_stat, t_p = stats.ttest_rel(b, a)
        try:
            w_stat, w_p = stats.wilcoxon(b, a)
        except ValueError as exc:                     # 全部差值为 0 时会抛
            w_stat, w_p = float("nan"), float("nan")
            print(f"[注意] {kind} Wilcoxon 无法计算：{exc}")
        print(f"\n[{kind}] E120 {a.mean():.6f} ± {a.std(ddof=1):.6f}（跨度 "
              f"{(a.max() - a.min()) / a.min() * 100:.2f}%）")
        print(f"       S8   {b.mean():.6f} ± {b.std(ddof=1):.6f}（跨度 "
              f"{(b.max() - b.min()) / b.min() * 100:.2f}%）")
        print(f"       逐 seed 变化：" +
              "  ".join(f"s{s} {(b[i] - a[i]) / a[i] * 100:+.2f}%" for i, s in enumerate(SEEDS)))
        print(f"       均值变化 {(b.mean() - a.mean()) / a.mean() * 100:+.2f}%   "
              f"配对 t={t_stat:.4f} p={t_p:.6f}   Wilcoxon W={w_stat:.1f} p={w_p:.6f}")
        agg_rows.append({
            "weights": kind, "n_seed": len(a),
            "e120_mean": a.mean(), "e120_std": a.std(ddof=1),
            "s8_mean": b.mean(), "s8_std": b.std(ddof=1),
            "delta_pct_mean": (b.mean() - a.mean()) / a.mean() * 100,
            "t_stat": t_stat, "t_p": t_p, "wilcoxon_W": w_stat, "wilcoxon_p": w_p,
        })

    # ---------- 3. 逐图胜率 ----------
    print("=" * 100)
    print("三、逐图胜率（同 seed 同图比 NME，谁小谁赢）")
    total_win = total_lose = total_tie = 0
    win_rows = {}
    for kind in ("best", "last"):
        win = lose = tie = 0
        per_seed_line = []
        for seed in SEEDS:
            pe = read_per_image(DIRS[("E120", kind)].format(seed=seed))
            ps = read_per_image(DIRS[("S8-full", kind)].format(seed=seed))
            if not pe or not ps:
                continue
            w = l = t = 0
            for img, row_e in pe.items():
                row_s = ps.get(img)
                if row_s is None:
                    continue
                ne, ns = float(row_e["nme"]), float(row_s["nme"])
                if ns < ne:
                    w += 1
                elif ns > ne:
                    l += 1
                else:
                    t += 1
            win, lose, tie = win + w, lose + l, tie + t
            per_seed_line.append(f"s{seed} {w}:{l}" + (f"({t} 平)" if t else ""))
        if win + lose:
            print(f"[{kind}] 合计 {win}:{lose}"
                  + (f"（{tie} 平）" if tie else "")
                  + f"  胜率 {win / (win + lose) * 100:.2f}%　逐 seed：" + "  ".join(per_seed_line))
            win_rows[kind] = {"weights": kind, "wins_s8": win, "losses_s8": lose, "ties": tie,
                              "total": win + lose + tie,
                              "win_rate_pct": win / (win + lose) * 100}
            if kind == "best":
                total_win, total_lose, total_tie = win, lose, tie

    # ---------- 4. 逐点 K0~K6 ----------
    print("=" * 100)
    print("四、逐点 K0~K6 中位像素误差（5 seed × 89 图合并）")
    k_rows = {}
    for kind in ("best", "last"):
        acc = {"E120": {k: [] for k in KP}, "S8-full": {k: [] for k in KP}}
        for seed in SEEDS:
            for group in ("E120", "S8-full"):
                pe = read_per_image(DIRS[(group, kind)].format(seed=seed))
                for row in pe.values():
                    for k in KP:
                        val = row.get(k)
                        if val not in (None, ""):
                            acc[group][k].append(float(val))
        if not acc["E120"][KP[0]]:
            continue
        print(f"[{kind}] {'点':<5}{'E120':>10}{'S8-full':>10}{'变化':>10}")
        k_rows[kind] = {"weights": kind}
        for k in KP:
            a = float(np.median(acc["E120"][k]))
            b = float(np.median(acc["S8-full"][k]))
            k_rows[kind][f"{k}_e120"] = a
            k_rows[kind][f"{k}_s8"] = b
            print(f"      {k:<5}{a:>10.2f}{b:>10.2f}{(b - a) / a * 100:>9.1f}%")

    # ---------- 落盘 ----------
    if agg_rows:
        path = R2_EVAL / "s8_5seed_pertest.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(agg_rows[0].keys()))
            w.writeheader()
            w.writerows(agg_rows)
        print("=" * 100)
        print(f"聚合检验结果 → {path}")

    # 逐图胜率 + 逐点中位误差合成一张小表，供 drawio 页直读（数字不经过人手抄）
    extra = []
    for kind in ("best", "last"):
        if kind not in win_rows:
            continue
        row = dict(win_rows[kind])
        row.update(k_rows.get(kind, {}))
        extra.append(row)
    if extra:
        path = R2_EVAL / "s8_5seed_extra.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(extra[0].keys()))
            w.writeheader()
            w.writerows(extra)
        print(f"逐图胜率与逐点误差 → {path}")
    print(f"best 合计逐图胜率：{total_win}:{total_lose}"
          + (f"（{total_tie} 平）" if total_tie else "")
          + f"  共 {total_win + total_lose + total_tie} 张")


if __name__ == "__main__":
    main()
