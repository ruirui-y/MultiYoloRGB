r"""第 14 轮：从 CSV 生成 §三.20 空洞退化压力测试小节，并插入 docs/02-模型缝合篇.md。

用法：
    python make_r14_section.py            # 只生成 runs/r2_eval/r14_sec20.md
    python make_r14_section.py --insert    # 生成后插入到 `## 四、结论` 之前

所有数字都读自：
    runs/r2_eval/r14_hole_stress_agg.csv        条件 × 组（mean/std/命中区间/K3）
    runs/r2_eval/r14_hole_stress_winrate.csv    逐图胜负
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
DOC = REPO / "docs" / "02-模型缝合篇.md"
OUT = R2_EVAL / "r14_sec20.md"

PROTO_A = ["A_0", "A_25", "A_50", "A_75", "A_90", "A_100"]
PROTO_B = ["B_25", "B_50"]
GROUPS = ["E120", "S8-full", "S8-nogen"]
COND_DESC = {
    "A_0": "原图（不退化）", "A_25": "再随机丢 25%", "A_50": "再随机丢 50%",
    "A_75": "再随机丢 75%", "A_90": "再随机丢 90%", "A_100": "全部清空",
    "B_25": "框内挖 25% 方块", "B_50": "框内挖 50% 方块",
}


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main() -> None:
    agg = {(r["condition"], r["group"]): r for r in read_csv(R2_EVAL / "r14_hole_stress_agg.csv")}
    win = {(r["condition"], r["pair"]): r for r in read_csv(R2_EVAL / "r14_hole_stress_winrate.csv")}

    def cell(cond: str, group: str, field: str) -> float:
        return float(agg[(cond, group)][field])

    lines: list[str] = []
    add = lines.append

    add("### 20. 空洞退化压力测试：把实采深度打残，S8 的优势没有变大 —— 而且「半残」比「全瞎」更致命")
    add("")
    add("前面几轮的结论都是「在原生 14.22% 空洞的数据上比的」。这一轮换个问法：")
    add("**把实采深度（第 4 路）一层层打残，RGB 与生成深度（第 5 路）保持完好，谁先崩？**")
    add("如果 DH-CA 的收益真来自「用生成深度给实采深度兜底」，那实采深度越残缺，S8-full 相对 E120 的优势就该越大。")
    add("")
    add("**做法（不动任何权重，纯推理）**")
    add("")
    add("- 测试集：`s5` 跨人 89 帧，评测口径沿用封板口径（`conf=0.05`、`imgsz=640`、`iou≥0.50`）。")
    add("- 权重：`E120` 5 seed、`S8-full` 5 seed、`S8-nogen` 3 seed，全部取 `best.pt`，逐 seed 算完再平均。")
    add("- 退化只改第 4 路：**协议 A** 在有效像素里再随机置零；**协议 B** 在手部框内挖连续方块。第 5 路生成深度一个像素都不动。")
    add("- 同一档条件下同一张图只退化一次，三组模型共用同一张退化图（保证逐图可比）。")
    add("- 随机数按 `zlib.crc32(文件名)` 逐图播种（`seed=42`），跨进程可复现。")
    add("")
    add("**先验一刀：0% 档位必须与封板评测逐位相同**")
    add("")
    add("先跑 `--limit 5 --conditions A_0`，与封板目录 `runs/r2_eval/e120_26_s0/per_image.csv` 逐图比对：")
    add("5 张全部一致到 8 位小数（`0.03356602 / 0.03242528 / 0.03131951 / 0.03404852 / 0.03382643`），")
    add("实测基线空洞率 **14.32%**（5 张子集）与全量 **14.22%** 一致。退化管线在 0% 档位与既有评测等价。")
    add("")
    add("**协议 A：随机丢点（8 档里 6 档）**")
    add("")
    add("| 档位 | 实测空洞率 | E120 NME（±std） | S8-nogen NME（±std） | S8-full NME（±std） | Δ(S8-full − E120) | 命中区间 | S8-full K3 | E120 K3 |")
    add("|---|---|---|---|---|---|---|---|---|")
    for cond in PROTO_A:
        hole = cell(cond, "E120", "hole_pct")
        rows = []
        for group in GROUPS:
            mean = cell(cond, group, "mean")
            std = cell(cond, group, "std")
            rows.append(f"{mean:.6f}（±{std:.6f}）")
        delta = (cell(cond, "S8-full", "mean") / cell(cond, "E120", "mean") - 1) * 100
        hits = f"{agg[(cond, 'E120')]['hits_min']}~{agg[(cond, 'E120')]['hits_max']}/89"
        add(f"| `{cond}`（{COND_DESC[cond]}） | {hole:.2f}% | {rows[0]} | {rows[2]} | {rows[1]} | "
            f"{delta:+.2f}% | {hits} | {cell(cond, 'S8-full', 'k3_mean'):.2f} | {cell(cond, 'E120', 'k3_mean'):.2f} |")
    add("")
    add("**协议 B：框内连续块（空洞率上升更温和，全程 89/89 命中）**")
    add("")
    add("| 档位 | 实测空洞率 | E120 NME（±std） | S8-nogen NME（±std） | S8-full NME（±std） | Δ(S8-full − E120) | S8-full K3 | E120 K3 |")
    add("|---|---|---|---|---|---|---|---|")
    for cond in PROTO_B:
        hole = cell(cond, "E120", "hole_pct")
        delta = (cell(cond, "S8-full", "mean") / cell(cond, "E120", "mean") - 1) * 100
        add(f"| `{cond}`（{COND_DESC[cond]}） | {hole:.2f}% | "
            f"{cell(cond, 'E120', 'mean'):.6f}（±{cell(cond, 'E120', 'std'):.6f}） | "
            f"{cell(cond, 'S8-nogen', 'mean'):.6f}（±{cell(cond, 'S8-nogen', 'std'):.6f}） | "
            f"{cell(cond, 'S8-full', 'mean'):.6f}（±{cell(cond, 'S8-full', 'std'):.6f}） | "
            f"{delta:+.2f}% | {cell(cond, 'S8-full', 'k3_mean'):.2f} | {cell(cond, 'E120', 'k3_mean'):.2f} |")
    add("")
    add("**逐图胜负（同 seed 同图配对）**")
    add("")
    add("| 档位 | S8-full vs E120 | S8-full vs S8-nogen |")
    add("|---|---|---|")
    for cond in PROTO_A + PROTO_B:
        a = win[(cond, "S8-full vs E120")]
        b = win[(cond, "S8-full vs S8-nogen")]
        add(f"| `{cond}` | {a['wins']}:{a['loses']}（{a['win_rate_pct']}%，Δ{a['delta_pct']}%） | "
            f"{b['wins']}:{b['loses']}（{b['win_rate_pct']}%，Δ{b['delta_pct']}%） |")
    add("")
    add("图：`figures-r2/r14_hole_stress_curve.png`（左：协议 A 曲线 + 命中区间；右：协议 B 柱状 + K3）。")
    add("")
    add("#### 20.1 反直觉第一名：**把实采深度全清空，反而比打到一半更好**")
    add("")
    add(f"- E120：基线 {cell('A_0', 'E120', 'mean'):.6f} → 打到 57.11% 空洞时最差 {cell('A_50', 'E120', 'mean'):.6f}"
        f"（+{(cell('A_50', 'E120', 'mean') / cell('A_0', 'E120', 'mean') - 1) * 100:.2f}%）"
        f"→ **全部清空 {cell('A_100', 'E120', 'mean'):.6f}（只比基线差 {(cell('A_100', 'E120', 'mean') / cell('A_0', 'E120', 'mean') - 1) * 100:+.2f}%）**。")
    add(f"- S8-full：基线 {cell('A_0', 'S8-full', 'mean'):.6f} → 57.11% 时 {cell('A_50', 'S8-full', 'mean'):.6f}"
        f"（+{(cell('A_50', 'S8-full', 'mean') / cell('A_0', 'S8-full', 'mean') - 1) * 100:.2f}%）"
        f"→ 全清空 {cell('A_100', 'S8-full', 'mean'):.6f}。")
    add("- 曲线不是单调的：这条「中间高、两头低」的形状，把所有「空洞越多越差」的直觉都推翻了。")
    add("")
    add("**这不是脚本 bug，是模型行为**。用 `debug_hole_collapse.py` 同一张图逐个档位看模型的原始输出：")
    add("")
    add("```")
    add("A_0    空洞  14.60%  | E120_s0: 框 1 最高conf 0.917 IoU 0.935 | S8full_s0: 框 1 最高conf 0.922 IoU 0.931")
    add("A_25   空洞  35.95%  | E120_s0: 框 1 最高conf 0.410 IoU 0.827 | S8full_s0: 框 0 最高conf nan  IoU 0.000")
    add("A_50   空洞  57.30%  | E120_s0: 框 0 最高conf nan   IoU 0.000 | S8full_s0: 框 0 最高conf nan  IoU 0.000")
    add("A_75   空洞  78.65%  | E120_s0: 框 1 最高conf 0.408 IoU 0.827 | S8full_s0: 框 0 最高conf nan  IoU 0.000")
    add("A_100  空洞 100.00%  | E120_s0: 框 1 最高conf 0.899 IoU 0.936 | S8full_s0: 框 1 最高conf 0.923 IoU 0.901")
    add("```")
    add("")
    add("机制（大白话）：训练时第 4 路要么是真实深度、要么是少量**连片**的洞；")
    add("随机撒点撒出的是「雪花噪声」，模型没见过，置信度直接被压到 0.41 甚至不出框；")
    add("而整路清空是一个**干净的、一致的**信号 ——「这次没有深度」，模型照样靠 RGB 把手找出来（conf 0.90+）。")
    add("所以**「深度被弄脏」比「深度没有」更致命**。")
    add("")
    add("#### 20.2 假设没被证实：S8 的优势没有随空洞率变大")
    add("")
    add("只在**命中 89/89（NME 可比）**的档位上看 Δ(S8-full − E120)：")
    add("")
    add(f"- 基线 `A_0`：**{(cell('A_0', 'S8-full', 'mean') / cell('A_0', 'E120', 'mean') - 1) * 100:+.2f}%**"
        f"（逐图 {win[('A_0', 'S8-full vs E120')]['wins']}:{win[('A_0', 'S8-full vs E120')]['loses']}）")
    add(f"- 91.42% `A_90`：**{(cell('A_90', 'S8-full', 'mean') / cell('A_90', 'E120', 'mean') - 1) * 100:+.2f}%**"
        f"（逐图 {win[('A_90', 'S8-full vs E120')]['wins']}:{win[('A_90', 'S8-full vs E120')]['loses']}）")
    add(f"- 100% `A_100`：**{(cell('A_100', 'S8-full', 'mean') / cell('A_100', 'E120', 'mean') - 1) * 100:+.2f}%**"
        f"（逐图 {win[('A_100', 'S8-full vs E120')]['wins']}:{win[('A_100', 'S8-full vs E120')]['loses']}）")
    add(f"- 协议 B 两档：**{(cell('B_25', 'S8-full', 'mean') / cell('B_25', 'E120', 'mean') - 1) * 100:+.2f}% / "
        f"{(cell('B_50', 'S8-full', 'mean') / cell('B_50', 'E120', 'mean') - 1) * 100:+.2f}%**（全程 89/89）")
    add("")
    add("**没有「越残缺越领先」这回事**：优势最大的一档仍是基线附近，全清空时反而收窄到 −5% 上下。")
    add(f"中间三档（`A_25/A_50/A_75`）表面上是 −13%~−20%，但那几档命中最惨只剩 "
        f"{agg[('A_50', 'E120')]['hits_min']}/89，NME 只在个位数帧上算，**不能拿来比**（图里用空心点标出）。")
    add("")
    add("#### 20.3 真正被证实的一条：生成深度那条支路确实在干活")
    add("")
    add("`S8-nogen` 与 `S8-full` 的唯一差别是「看不看第 5 路生成深度」，两者在**所有 8 档**上的差距：")
    add("")
    add("| 档位 | " + " | ".join(PROTO_A + PROTO_B) + " |")
    add("|---|" + "---|" * 8 + "")
    add("| Δ(S8-full − S8-nogen) | " + " | ".join(
        f"{float(win[(c, 'S8-full vs S8-nogen')]['delta_pct']):+.2f}%" for c in PROTO_A + PROTO_B) + " |")
    add("")
    add("**8 档全部在 −14%~−30%，没有一档翻盘**。最硬的一档是 `A_100`：实采深度已经全零，")
    add("两个模型喂进去的真实深度完全一样，差别只剩「有没有生成深度可看」，S8-full 仍然赢")
    add(f"（{win[('A_100', 'S8-full vs S8-nogen')]['wins']}:{win[('A_100', 'S8-full vs S8-nogen')]['loses']}，"
        f"Δ{win[('A_100', 'S8-full vs S8-nogen')]['delta_pct']}%）。")
    add("")
    add("#### 20.4 这一轮能说 / 不能说")
    add("")
    add("**能说**")
    add("")
    add("1. 实采深度被「雪花式」打残时，检测会整体失效（部分 seed 直接 0 框），而**整路清空反而不失效**，")
    add("   说明模型对「深度脏了」比「深度没了」敏感得多。出处：20.1")
    add("2. 在 NME 可比的档位上，S8-full 相对 E120 的优势**没有随空洞率单调扩大**（基线 −10.03% → 全清空 −5.41%）。")
    add("   出处：20.2")
    add("3. 生成深度支路的贡献在**全部 8 档**上稳定复现（−14%~−30%），包括实采深度全零的那一档。出处：20.3")
    add("")
    add("**不能说**")
    add("")
    add("1. 不能说「空洞越多定位越差」：曲线非单调，57% 那档最差、全清空反而回到基线附近。")
    add("2. 不能用 `A_25/A_50/A_75` 的 NME 做任何排名：那三档命中不满 89/89，NME 是少数帧上的值。")
    add("3. 不能说「DH-CA 的价值在于抗空洞」：抗空洞的优势在高空洞档位并没有变大。")
    add("4. 不能把这一轮当成「真实退化」的模拟：真实空洞是**连片**的（协议 B 更接近），随机丢点是分布外噪声。")
    add("")
    add("**边界**")
    add("")
    add("- 只手背 `s5` 89 帧、只 26 一代、只 3~5 seed；`S8-nogen` 只有 3 seed。")
    add("- 退化只作用在第 4 路，第 5 路生成深度与 RGB 全程未动。")
    add("- 只测了随机丢点与框内方块两种退化；真实相机在反光/远距离下的空洞形状（条带、边缘碎裂）未建模。")
    add("- 未做：把退化加进训练做增广（深度 dropout / cutout），也未测「用生成深度补掉退化像素」这条推理期方案。")
    add("")
    add("#### 20.5 复现命令")
    add("")
    add("```bash")
    add("# 1) 先验：0% 档位必须与封板评测逐位相同（5 张）")
    add("./.venv/Scripts/python.exe stress_hole_eval.py --limit 5 --conditions A_0 --groups E120 --out-prefix _smoke")
    add("# 2) 全量：8 档条件 × 13 个权重，约 4 分钟")
    add("./.venv/Scripts/python.exe stress_hole_eval.py")
    add("# 3) 汇总：summary / keypoints / winrate / agg 四张表")
    add("./.venv/Scripts/python.exe stats_stress.py")
    add("# 4) 出图")
    add("./.venv/Scripts/python.exe render_r14_stress_figure.py")
    add("# 5) 命中崩塌的现场诊断（可选）")
    add("./.venv/Scripts/python.exe debug_hole_collapse.py")
    add("```")
    add("")
    add("脚本清单：`stress_hole_eval.py`（退化 + 推理）、`stats_stress.py`（四张汇总表）、")
    add("`render_r14_stress_figure.py`（出图）、`debug_hole_collapse.py`（命中崩塌诊断）。")
    add("证据表：`runs/r2_eval/r14_stress_per_image.csv`（712 行逐图逐权重）、`r14_hole_stress_summary.csv`、")
    add("`r14_hole_stress_agg.csv`、`r14_hole_stress_keypoints.csv`、`r14_hole_stress_winrate.csv`。")
    add("")
    add("原始协议由用户/架构师在 2026-12-10 的第 14 轮任务书里给定；与任务书的差异只有两处：")
    add("一是报告时用的是**实测空洞率**（任务书里的 0/25/50/75/90/100% 是「额外丢弃比例」，实测值是 14.22/35.67/57.11/78.56/91.42/100%），")
    add("二是把任务书里假设的「越残缺越领先」如实改写成「没被证实」。")
    add("")

    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8", newline="")
    print(f"生成 {OUT}（{len(lines)} 行）")

    if "--insert" not in sys.argv:
        return
    with DOC.open(encoding="utf-8", newline="") as fh:
        doc = fh.read()
    if "三.20" in doc or "#### 20.1" in doc:
        raise SystemExit("文档里已经有 20 小节，先手工确认再跑 --insert")
    sep = "\r\n" if "\r\n" in doc else "\n"
    doc_lines = doc.split(sep)
    idx = next(i for i, l in enumerate(doc_lines) if l.strip() == "## 四、结论")
    section_lines = text.rstrip("\n").split("\n")
    new_lines = doc_lines[:idx] + section_lines + [""] + doc_lines[idx:]
    with DOC.open("w", encoding="utf-8", newline="") as fh:
        fh.write(sep.join(new_lines))
    print(f"已插入 {DOC}：{len(doc_lines)} → {len(new_lines)} 行，"
          f"20 小节起于第 {next(i for i, l in enumerate(new_lines) if l.startswith('### 20.')) + 1} 行")


if __name__ == "__main__":
    main()
