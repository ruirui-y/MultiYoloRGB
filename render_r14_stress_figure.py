r"""第 14 轮出图：实采深度空洞退化压力测试（协议 A 曲线 + 协议 B 柱状）。

输入（全部由 stress_hole_eval.py / stats_stress.py 生成）：
    runs/r2_eval/r14_hole_stress_agg.csv       条件 × 组（跨 seed 均值/std/命中区间/K3）
    runs/r2_eval/r14_hole_stress_winrate.csv   逐图胜负
输出：
    docs/figures-r2/r14_hole_stress_curve.png

判读口径：x 轴是「实测实采空洞率」（不是任务书里写的丢弃比例，因为原图本来就有 14.22% 的洞）；
命中区间标在 x 轴下方，命中不是 89/89 的条件用空心标记 + 阴影标出「NME 不可比」。
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from render_r2_figures import OUT, setup_font   # noqa: E402

R2_EVAL = Path(__file__).resolve().parent / "runs" / "r2_eval"
AGG = R2_EVAL / "r14_hole_stress_agg.csv"
PROTO_A = ["A_0", "A_25", "A_50", "A_75", "A_90", "A_100"]
PROTO_B = ["B_25", "B_50"]
STYLE = {"E120": ("#1f77b4", "o"), "S8-full": ("#2ca02c", "s"), "S8-nogen": ("#7f7f7f", "^")}


def read_rows() -> dict[tuple[str, str], dict]:
    with AGG.open(encoding="utf-8-sig", newline="") as fh:
        return {(r["condition"], r["group"]): r for r in csv.DictReader(fh)}


def main() -> None:
    rows = read_rows()
    setup_font()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(15.5, 6.4),
                                     gridspec_kw={"width_ratios": [1.45, 1.0]})

    # ---- 左：协议 A 曲线 ----
    for group, (color, marker) in STYLE.items():
        xs, ys, es, full = [], [], [], []
        for cond in PROTO_A:
            r = rows[(cond, group)]
            xs.append(float(r["hole_pct"]))
            ys.append(float(r["mean"]))
            es.append(float(r["std"]))
            full.append(int(r["hits_min"]) == 89)
        ax_a.errorbar(xs, ys, yerr=es, color=color, marker=marker, markersize=9,
                      linewidth=2.0, capsize=4, label=f"{group}（{len(xs)} 档）", zorder=3)
        # 命中不满的条件画空心大圈，提示「NME 不可比」
        for x, y, ok in zip(xs, ys, full):
            if not ok:
                ax_a.plot([x], [y], marker=marker, markersize=17, markerfacecolor="none",
                          markeredgecolor=color, markeredgewidth=2.2, zorder=4)

    ax_a.axvspan(25, 85, color="#d62728", alpha=0.08, zorder=0)
    ax_a.text(72, 0.0455, "命中崩塌区：部分 seed 检测不到手\nNME 只在少数帧上算；空心点 = 命中不满 89/89",
              ha="center", va="top", fontsize=10.5, color="#8b1a1a")
    for cond in PROTO_A:
        r = rows[(cond, "E120")]
        ax_a.text(float(r["hole_pct"]), 0.0268, f"{r['hits_min']}~{r['hits_max']}/89",
                  ha="center", va="top", fontsize=10.5, color="#444444")
    ax_a.text(14.2, 0.0262, "命中：", ha="left", va="top", fontsize=10.5, color="#444444")
    ax_a.set_xlabel("实测实采深度空洞率（%，原图基线 14.22%）", fontsize=13)
    ax_a.set_ylabel("NME（越低越好，5/5/3 seed 均值 ± 标准差）", fontsize=13)
    ax_a.set_title("协议 A：随机丢点 —— 全清空反而比半残更好", fontsize=14, fontweight="bold")
    ax_a.set_ylim(0.0252, 0.0475)
    ax_a.grid(alpha=0.3)
    ax_a.legend(fontsize=12, loc="upper left")

    # ---- 右：协议 B 柱状（NME + K3） ----
    x = range(len(PROTO_B))
    width = 0.26
    for i, (group, (color, _)) in enumerate(STYLE.items()):
        nme = [float(rows[(c, group)]["mean"]) for c in PROTO_B]
        nme_err = [float(rows[(c, group)]["std"]) for c in PROTO_B]
        ax_b.bar([xi + (i - 1) * width for xi in x], nme, width, yerr=nme_err, capsize=4,
                 color=color, alpha=0.85, label=group)
        for xi, value in zip(x, nme):
            ax_b.text(xi + (i - 1) * width, value + 0.0011, f"{value:.5f}",
                      ha="center", va="bottom", fontsize=9.5, color="#222222")
    ticks = []
    for cond in PROTO_B:
        k3s = " / ".join(f"{float(rows[(cond, g)]['k3_mean']):.1f}" for g in STYLE)
        ticks.append(f"{cond}（框内 {'25' if cond == 'B_25' else '50'}%，"
                     f"实测 {float(rows[(cond, 'E120')]['hole_pct']):.1f}%）\n"
                     f"K3: {k3s}")
    ax_b.set_xticks(list(x))
    ax_b.set_xticklabels(ticks, fontsize=10.5)
    ax_b.set_ylabel("NME（越低越好）", fontsize=13)
    ax_b.set_ylim(0.0, 0.043)
    ax_b.set_title("协议 B：框内连续块 —— S8-full 稳定领先\n（命中全程 89/89）",
                   fontsize=14, fontweight="bold")
    ax_b.grid(alpha=0.3, axis="y")
    ax_b.legend(fontsize=12, loc="upper left")

    fig.suptitle("第 14 轮：实采深度空洞退化压力测试（s5 跨人 89 帧，零训练）",
                 fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "r14_hole_stress_curve.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print(f"出图 {path}（{path.stat().st_size} B）")


if __name__ == "__main__":
    main()
