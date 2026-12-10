r"""第 13 轮：把 §三.19 的正文按 CSV 数字生成出来（避免手抄数字抄错）。

用法：
    python make_semi_section.py > runs/r2_eval/semi_sec19.md
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2 = REPO / "runs" / "r2_eval"


def read(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def core(group: str, kind: str) -> dict:
    for r in read(R2 / "semi_core_table.csv"):
        if r["group"] == group and r["kind"] == kind:
            return r
    raise KeyError(f"{group}/{kind}")


def win(pair: str, kind: str) -> dict:
    for r in read(R2 / "semi_winrate.csv"):
        if r["pair"] == pair and r["kind"] == kind:
            return r
    raise KeyError(f"{pair}/{kind}")


def test(pair: str, kind: str) -> dict:
    for r in read(R2 / "semi_pertest.csv"):
        if r["pair"] == pair and r["kind"] == kind:
            return r
    raise KeyError(f"{pair}/{kind}")


def kp(pair: str, kind: str) -> dict[str, dict]:
    return {r["keypoint"]: r for r in read(R2 / "semi_keypoints.csv")
            if r["pair"] == pair and r["kind"] == kind}


def pseudo_stats() -> tuple[dict, dict, dict]:
    rows = read(R2 / "semi_pseudo_stats.csv")
    per_session = {}
    for r in rows:
        s = per_session.setdefault(r["session"], {"total": 0, "gate1": 0, "sel": 0})
        s["total"] += 1
        s["gate1"] += int(r["gate1"])
        s["sel"] += int(r["selected"])
    sig = [float(r["sigma_mean"]) for r in rows if r["gate1"] == "1"]
    import numpy as np
    pct = {q: float(np.percentile(sig, q)) for q in (10, 25, 50, 60, 75, 90)}
    return per_session, pct, {"total": len(rows), "gate1": sum(1 for r in rows if r["gate1"] == "1"),
                              "sel": sum(1 for r in rows if r["selected"] == "1")}


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for row in rows:
        out.append("| " + " | ".join(row) + " |")
    return "\n".join(out)


def main() -> None:
    per_session, pct, tot = pseudo_stats()
    lines: list[str] = []

    lines.append("### 三.19 半监督伪标签：189 帧无标注右手数据补进训练集，两组都没有变好")
    lines.append("")
    lines.append("**动了哪里**")
    lines.append("")
    lines.append("- 新建 `make_semi_pseudo.py`：用第 6 轮 5 颗 `s8_dhca_26_s{0..4}/weights/best.pt` 教师集成，"
                 "对 s7/s9/s11 三组**右手无标注**帧做三重门控伪标签（框共识 → 7 点离散度 → 逐坐标中位数）。")
    lines.append("- 新建 `build_hand_r2_semi.py`：生成 `hand_r2_semi`（第 4 通道 = 原生实采）与 "
                 "`hand_r2_semi_fuse`（第 4 通道 = 洞外真实 + 洞里生成）两套数据集，"
                 "val/test 与 `hand_r2` 逐字节相同，train 多出伪标签帧。")
    lines.append("- 改 `s8_dh_ca.py`（加 `set_fuse_images()`）与 `train_s8.py`（加 `--gen-images`）："
                 "S8 的第 5 路生成深度可以指向 `hand_r2_semi_fuse`，不传则行为与之前逐位一致。")
    lines.append("- 新建 `launch_semi.sh` / `semi_chain.sh` / `eval_semi.sh` / `collect_semi.py` / `stats_semi.py`。")
    lines.append("")
    lines.append("**数据闸门（三重门控全过才入选）**")
    lines.append("")
    lines.append(table(
        ["session", "总帧数", "门控①：5/5 教师框一致", "门控②：σ_nme ≤ 0.015 且取最稳前 60%"],
        [[s, str(v["total"]), str(v["gate1"]), str(v["sel"])] for s, v in per_session.items()]
        + [["**合计**", f"**{tot['total']}**", f"**{tot['gate1']}**", f"**{tot['sel']}**"]]))
    lines.append("")
    lines.append(f"- 门控①通过率 {tot['gate1'] / tot['total'] * 100:.1f}%（{tot['gate1']}/{tot['total']}）："
                 "五个教师在这一批无标注帧上全部「唯一手部框 + "
                 "与均值框 IoU ≥ 0.85」，没有一帧因为框不一致被刷掉。")
    lines.append(f"- σ_nme 分位：P10={pct[10]:.5f}、P25={pct[25]:.5f}、P50={pct[50]:.5f}、"
                 f"P60={pct[60]:.5f}、P75={pct[75]:.5f}、P90={pct[90]:.5f}，"
                 f"取前 60% 后实际阈值 **{pct[60]:.5f}**（低于任务书要求的 0.015 上限）。")
    real_n = 146
    lines.append(f"- 入选 {tot['sel']} 帧 ≤ 200，按任务书规则**不复制真值**：train = {real_n} 真值 + {tot['sel']} 伪标签 "
                 f"= {real_n + tot['sel']} 张（伪标签占 {tot['sel'] / (real_n + tot['sel']) * 100:.1f}%），"
                 "val 30 / test 89 与 `hand_r2` 逐字节相同（`build_hand_r2_semi.py` 自检已核）。")
    lines.append("- 伪标签帧第 4 通道：实采版洞像素 13.8963%；融合版洞 0%、洞里填成饱和(255) 1.1497%、"
                 "洞外拟合失败 0 帧。")
    lines.append("- 伪标签自检：189 个标签字段数全为 26、`vis` 全为 2、框无越界、7 个关键点全部落在框内。")
    lines.append("")
    lines.append("**跑出来什么（s5 换人 89 帧，best/last 分开算，全部 89/89 命中）**")
    lines.append("")

    for kind, cn in (("best", "best.pt"), ("last", "last.pt")):
        rows = []
        for group in ("E120", "S8-full", "E120_Semi", "S8_Semi"):
            r = core(group, kind)
            rows.append([group, r["n_seed"], r["per_seed"].replace(" / ", " / "),
                         r["mean"], r["std"], r["span_pct"] + "%",
                         r["delta_vs_E120_mean_pct"] + "%"])
        lines.append(f"{cn}：")
        lines.append("")
        lines.append(table(["组", "seed 数", "逐 seed NME", "均值", "标准差", "组内跨度",
                            "相对 E120（5 seed 池）"], rows))
        lines.append("")

    lines.append("**与前 3 颗种子对齐的 apples-to-apples 对比（同一批 seed 0/1/2，避免拿 3 颗去比 5 颗）**")
    lines.append("")
    summary = read(R2 / "semi_summary.csv")

    def three_seed(group: str, kind: str) -> tuple[str, str, list[str]]:
        vals = sorted(float(r["nme"]) for r in summary
                      if r["group"] == group and r["kind"] == kind and int(r["seed"]) < 3)
        mean = statistics.fmean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        return f"{mean:.6f}", f"{std:.6f}", [f"{v:.6f}" for v in vals]

    base3 = {kind: float(three_seed("E120", kind)[0]) for kind in ("best", "last")}
    rows = []
    for group in ("E120", "S8-full", "E120_Semi", "S8_Semi"):
        cells = []
        for kind in ("best", "last"):
            mean_s, std_s, per = three_seed(group, kind)
            delta = (float(mean_s) / base3[kind] - 1) * 100
            cells += [mean_s, std_s, f"{delta:+.2f}%"]
        rows.append([group, cells[0], cells[1], cells[2], cells[3], cells[4], cells[5]])
    lines.append(table(["组", "best 均值", "best 标准差", "best 相对 E120", "last 均值",
                        "last 标准差", "last 相对 E120"], rows))
    lines.append("")
    lines.append("（每格都是 seed 0/1/2 的 3 颗；E120 与 S8-full 也只取前 3 颗，和半监督那 3 颗完全同种子。）")
    lines.append("")
    lines.append("**逐图胜负与配对检验（同 seed、同图配对；3 seed × 89 图 = 267 对）**")
    lines.append("")
    rows = []
    for pair in ("E120_Semi vs E120", "S8_Semi vs S8-full", "S8_Semi vs E120_Semi", "S8_Semi vs E120"):
        for kind in ("best", "last"):
            w = win(pair, kind)
            t = test(pair, kind)
            rows.append([pair, kind, f"{w['wins']}:{w['loses']}", w["win_rate_pct"] + "%",
                         t["delta_pct"] + "%", t["t_p"], t["wilcoxon_p"]])
    lines.append(table(["对比", "权重", "胜:负", "胜率", "均值差", "配对 t 的 p", "Wilcoxon 的 p"], rows))
    lines.append("")

    lines.append("**K0~K6 逐点中位像素误差（池化 3 seed × 89 图，K3 是深度差最大的点）**")
    lines.append("")
    kp_pairs = [("S8_Semi vs E120_Semi", "半监督内部：S8 减 E120"),
                ("S8_Semi vs S8-full", "半监督 S8 减原 S8"),
                ("E120_Semi vs E120", "半监督 E120 减原 E120")]
    for pair, label in kp_pairs:
        for kind in ("best",):
            table_kp = kp(pair, kind)
            rows = [[f"K{i}", table_kp[f"K{i}"]["b_median"], table_kp[f"K{i}"]["a_median"],
                     table_kp[f"K{i}"]["delta_mean_pct"] + "%"] for i in range(7)]
            lines.append(f"{label}（{kind}，左=被减组，右=半监督组）：")
            lines.append("")
            lines.append(table(["关键点", "被减组中位", "半监督组中位", "均值变化"], rows))
            lines.append("")

    lines.append("**能说的**")
    lines.append("")
    e3 = {k: float(three_seed("E120", k)[0]) for k in ("best", "last")}
    s3 = {k: float(three_seed("S8-full", k)[0]) for k in ("best", "last")}
    es3 = {k: float(three_seed("E120_Semi", k)[0]) for k in ("best", "last")}
    ss3 = {k: float(three_seed("S8_Semi", k)[0]) for k in ("best", "last")}
    w_e, t_e = win("E120_Semi vs E120", "best"), test("E120_Semi vs E120", "best")
    w_el, t_el = win("E120_Semi vs E120", "last"), test("E120_Semi vs E120", "last")
    w_s, t_s = win("S8_Semi vs S8-full", "best"), test("S8_Semi vs S8-full", "best")
    w_sl, t_sl = win("S8_Semi vs S8-full", "last"), test("S8_Semi vs S8-full", "last")
    w_x, t_x = win("S8_Semi vs E120_Semi", "best"), test("S8_Semi vs E120_Semi", "best")
    k_ss = kp("S8_Semi vs S8-full", "best")
    k_cross = kp("S8_Semi vs E120_Semi", "best")
    lines.append(f"1. 伪标签本身是干净的：{tot['gate1']}/{tot['total']} 帧通过 5 教师框共识，"
                 f"{tot['sel']} 帧 σ_nme 全部 ≤ {pct[60]:.5f}，标签 7 点全在框内、vis 全为 2、框无越界。")
    lines.append(f"2. **两组半监督都没有变好**（同种子对齐）：E120_Semi best {es3['best']:.6f} vs E120 "
                 f"{e3['best']:.6f}（{(es3['best'] / e3['best'] - 1) * 100:+.2f}%，配对 p={t_e['t_p']}，"
                 f"逐图只赢 {w_e['win_rate_pct']}%）；S8_Semi best {ss3['best']:.6f} vs S8-full "
                 f"{s3['best']:.6f}（{(ss3['best'] / s3['best'] - 1) * 100:+.2f}%，p={t_s['t_p']}，"
                 f"逐图只赢 {w_s['win_rate_pct']}%）。last 同向："
                 f"{(es3['last'] / e3['last'] - 1) * 100:+.2f}%（p={t_el['t_p']}，不显著）与 "
                 f"{(ss3['last'] / s3['last'] - 1) * 100:+.2f}%（p={t_sl['t_p']}）。")
    lines.append(f"3. **误差是搬家，不是整体缩小**：S8_Semi 相对 S8-full，K3 中位由 "
                 f"{k_ss['K3']['b_median']} 涨到 {k_ss['K3']['a_median']}（均值 +{k_ss['K3']['delta_mean_pct']}%）、"
                 f"K1 +{k_ss['K1']['delta_mean_pct']}%、K5 +{k_ss['K5']['delta_mean_pct']}%；"
                 f"而 K0 {k_ss['K0']['delta_mean_pct']}%、K2 {k_ss['K2']['delta_mean_pct']}%、"
                 f"K6 {k_ss['K6']['delta_mean_pct']}%。")
    lines.append(f"4. DH-CA 在**同一份半监督数据**上仍然赢自家 E120：S8_Semi vs E120_Semi best "
                 f"{(ss3['best'] / es3['best'] - 1) * 100:+.2f}%（{w_x['wins']}:{w_x['loses']}，p={t_x['t_p']}）；"
                 f"K3 上 S8_Semi {k_cross['K3']['a_median']} vs E120_Semi {k_cross['K3']['b_median']}"
                 f"（{k_cross['K3']['delta_mean_pct']}%）。")
    lines.append("")
    lines.append("**不能说的**")
    lines.append("")
    lines.append("1. 不能说「伪标签有害」是通则：只试了 189 帧、只补训练集、只 3 颗种子、只 120 轮一套配方；"
                 "置信度加权损失、EMA 自训练、增广一致性、更多帧都没试。")
    lines.append("2. 不能说变差就是因为「标签噪声」：σ≈0.012 只是候选解释；训练步数也从 146 张的 37 iter/epoch "
                 "变成 335 张的 84 iter/epoch（120 轮总更新数 ×2.27），优化轨迹本身也变了，两者分不开。")
    lines.append("3. 不能说「K0 被修好了」：S8_Semi 的 K0 均值确实比 S8-full 低 "
                 f"{abs(float(k_ss['K0']['delta_mean_pct'])):.2f}%，但它相对 E120_Semi 反而高 "
                 f"{k_cross['K0']['delta_mean_pct']}%，两个对照方向不一致。")
    lines.append("4. 不能说「融合第 4 通道在伪标签上更好」：融合版这次只建了数据集没单独训练。")
    lines.append("")
    lines.append("**边界**")
    lines.append("")
    lines.append("- 只手背、只 26 一代、3 颗配对种子、epochs=120/patience=120 一套口径。")
    lines.append("- 伪标签帧全部来自 s7/s9/s11（右手无标注），未触碰左手 session、未触碰测试集 s5 与真值 s1/s3；"
                 "val/test 与 `hand_r2` 逐字节相同（已核）。")
    lines.append("- 门控阈值是任务书给死的（IoU≥0.85、σ≤0.015、前 60%），没有做阈值扫描。")
    lines.append("- 训练集从 146 涨到 335，epochs 仍是 120（沿用基线配方），没有为「数据变多」重调轮数或学习率。")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
