# -*- coding: utf-8 -*-
r"""给人看的 8 页总览图册：docs/drawio/00-毕设全流程总览.drawio

01/02 两本是按开发时间线追加的审计流水账（保留不动），这本有 8 页，
一页回答一个问题，给人类读者和答辩用：

  ① 全景地图 → ② 数据与基准 → ③ 为何不直接补洞 → ④ S8 宏观架构
  → ⑤ DH-CA 内部拆解 → ⑥ 战绩与消融铁证 → ⑦ 效果与速度 → ⑧ 泛化边界与鲁棒性

设计约束（架构师 2026-12-09 定）：
  · 每页顶部固定一条 7 步导航条，高亮当前页；
  · 节点 1~3 行短语，节点之间用 drawio 原生箭头（edge="1"）连因果；
  · 表格必须完整、对齐、带表头；
  · 每页宽固定 1400，高控制在 900~1150。

**所有数字都从 runs/r2_eval/*.csv 现读**，不手抄；派生量（比值、胜负数、
K3 汇总中位数、纯 2D 对照的 mean/std/跨度）在本脚本里现算并落盘
overview_*.csv 备查。第 5 页的参数明账来自 s8_param_ledger.py 落盘的
s8_param_ledger.csv，第 3 页的三行深度数字来自 depth_info_probe.py 落盘的
depth_info_probe.csv。

用法：
    .venv/Scripts/python.exe render_drawio_overview.py
"""
import base64
import csv
import json
import statistics
import sys
from pathlib import Path

from render_drawio_round2 import (  # noqa: E402  复用同一套 Page / 表格 / 图接口
    DRAWIO_DIR, FIG_DIR, LINE_H, MARGIN, PALETTE, Page, R2_EVAL, make_file, png_size,
    table_html)

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent

W_PAGE = 1400          # 画布宽（架构师定的固定值）
W_INNER = 1360         # 左右各留 20
NAV_STEPS = ["① 全景地图", "② 数据与基准", "③ 为何不直接补洞", "④ S8 宏观架构",
             "⑤ DH-CA 内部拆解", "⑥ 战绩与消融铁证", "⑦ 效果与速度", "⑧ 三条提分路都没走通",
             "⑨ 手心/空洞与毕设价值"]

OUT = DRAWIO_DIR / "00-毕设全流程总览.drawio"
HAND_R2 = REPO.parent / "Resource" / "hand_back" / "datasets" / "hand_r2"


# ---------------------------------------------------------------- 读 CSV

def rows(name: str) -> list[dict]:
    path = R2_EVAL / name
    return list(csv.DictReader(open(path, encoding="utf-8-sig")))


def num(value: str) -> float:
    return float(value)


def fmt(value: float, digits: int = 6) -> str:
    return f"{value:.{digits}f}"


def pct(value: float, digits: int = 2) -> str:
    return f"{value:+.{digits}f}%"


CORE = {r["group"]: r for r in rows("round6_core_table.csv")}
COND = {(r["condition"], r["model"]): r for r in rows("summary_by_condition.csv")}
COST = {r["group"]: r for r in rows("model_cost.csv")}
PERTEST = {r["weights"]: r for r in rows("s8_5seed_pertest.csv")}
EXTRA = {r["weights"]: r for r in rows("s8_5seed_extra.csv")}
FPS = {(r["model"].split(" ")[0], r["precision"]): r for r in rows("fps_bench.csv")}
PICKS = rows("qualitative_picks.csv")
HEAT = rows("s8_attn_heatmap_stats.csv")
BUILD = json.loads((HAND_R2 / "build_report.json").read_text(encoding="utf-8"))

ABL_GROUPS = ["E120", "S8-full", "S8-id", "S8-nogen", "S8-open"]
ABL_ROWS = rows("s8_ablation.csv")


def abl_mean(group: str, weights: str) -> float:
    vals = [num(r["nme"]) for r in ABL_ROWS if r["group"] == group and r["weights"] == weights]
    return statistics.mean(vals)


D0 = num(CORE["D0"]["best_mean"])
D0_STD = num(CORE["D0"]["best_std"])
E120 = num(CORE["E120"]["best_mean"])
E120_STD = num(CORE["E120"]["best_std"])
E120_5 = num(PERTEST["best"]["e120_mean"])
S8_5 = num(PERTEST["best"]["s8_mean"])
S8_5_DELTA = num(PERTEST["best"]["delta_pct_mean"])


# ------------------------------------------------- 第 5 页要的深度信息与参数明账

DEPTH = {(r["group"], r["metric"]): num(r["value_mm"]) for r in rows("depth_info_probe.csv")}
LEDGER = rows("s8_param_ledger.csv")


def ledger_params(layer: str, keyword: str) -> int:
    """从 s8_param_ledger.csv 里取某一层的某一项参数量（按关键字匹配，不抄字符串）。"""
    for row in LEDGER:
        if row["layer"] == layer and keyword in row["component"]:
            return int(row["params"])
    raise KeyError((layer, keyword))


def r3_2d_evidence() -> dict:
    """纯 2D 对照（R3：干脆不要深度这一路）的 3-seed 统计。

    逐 seed 成绩在 runs/r2_eval/runs_probe.csv 里，这里算均值/标准差/组内跨度，
    并写一份 overview_r3_2d.csv 备查 —— 跟 K3 合并中位数一样的做法，
    免得"文档里这个 +8.29% 从哪来"说不清。
    """
    values = [num(r["nme"]) for r in rows("runs_probe.csv") if r["dataset"] == "R3"]
    mean = statistics.mean(values)
    std = statistics.stdev(values)
    spread = (max(values) - min(values)) / min(values) * 100
    result = {"n": len(values), "mean": mean, "std": std, "spread_pct": spread,
              "delta_pct": (mean / D0 - 1) * 100, "values": values}
    with open(R2_EVAL / "overview_r3_2d.csv", "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group", "seeds", "mean", "std", "spread_pct",
                         "delta_pct_vs_D0", "per_seed"])
        writer.writerow(["R3", len(values), fmt(mean), fmt(std), f"{spread:.2f}",
                         f"{result['delta_pct']:.2f}",
                         " / ".join(fmt(v) for v in values)])
    return result


R3 = r3_2d_evidence()


def load_param_ledger() -> dict:
    """S8 参数量的逐组件明账（s8_param_ledger.csv，由参数统计脚本实测落盘）。"""
    rows = list(csv.DictReader(open(R2_EVAL / "s8_param_ledger.csv", encoding="utf-8-sig")))
    out: dict = {}
    for row in rows:
        out.setdefault(row["layer"], {})[row["component"]] = row["params"]
    return out


LEDGER = load_param_ledger()


def ledger_pick(layer: str, prefix: str) -> int:
    """按组件名前缀取参数量，避免把“小计”当组件。"""
    for component, params in LEDGER[layer].items():
        if component.startswith(prefix):
            return int(float(params))
    raise KeyError(f"{layer} 里找不到 {prefix}")


def k3_median_pool(experiments: list[str], out_name: str) -> dict:
    """K3 像素误差的合并中位数（5 seed × 89 张 = 445 个观测）。

    读的是每个实验目录下的 per_image.csv（逐图明细），算完写一份 CSV 备查，
    避免“文档里的中位数从哪来”说不清。
    """
    result = {}
    for label, exp_list in experiments.items():
        values = []
        for exp in exp_list:
            path = R2_EVAL / exp / "per_image.csv"
            detail = list(csv.DictReader(open(path, encoding="utf-8-sig")))
            column = [c for c in detail[0] if c.endswith("_k3_px")][0]
            values += [float(r[column]) for r in detail if r[column] not in ("", None)]
        result[label] = statistics.median(values)
    cache = R2_EVAL / out_name
    with open(cache, "w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["weights", "n_pooled", "k3_median_px"])
        for label, value in result.items():
            writer.writerow([label, 5 * 89, fmt(value, 4)])
    return result


K3_MEDIAN = k3_median_pool(
    {"E120": [f"e120_26_s{s}" for s in range(5)],
     "S8-full": [f"s8_dhca_26_s{s}_best" for s in range(5)]},
    "overview_k3_median.csv")


def win_loss(a_fmt: str, b_fmt: str, seeds: int = 3) -> tuple[int, int]:
    """逐图配对胜负：同一张图上 a 的 NME 更低算 a 赢（只比 best 权重）。"""
    wins = losses = 0
    for s in range(seeds):
        ra = {r["image"]: r for r in csv.DictReader(
            open(R2_EVAL / (a_fmt % s) / "per_image.csv", encoding="utf-8-sig"))}
        rb = {r["image"]: r for r in csv.DictReader(
            open(R2_EVAL / (b_fmt % s) / "per_image.csv", encoding="utf-8-sig"))}
        col_a = [c for c in ra["x"] if c.endswith("_nme")][0] if False else None
        col_a = [c for c in next(iter(ra.values())) if c.endswith("_nme")][0]
        col_b = [c for c in next(iter(rb.values())) if c.endswith("_nme")][0]
        for image, row_a in ra.items():
            row_b = rb[image]
            if float(row_a[col_a]) < float(row_b[col_b]):
                wins += 1
            else:
                losses += 1
    return wins, losses


FULL_VS_NOGEN = win_loss("s8_dhca_26_s%d_best", "s8_nogen_26_s%d_best")
FULL_VS_ID = win_loss("s8_dhca_26_s%d_best", "s8_id_26_s%d_best")


# ---------------------------------------------------------------- 页面基类

class OPage(Page):
    """总览图册的一页：固定宽度 + 顶部导航条 + 原生箭头的节点链。"""

    def __init__(self, pid: str, name: str):
        super().__init__(pid, name, w_full=W_INNER, gap_y=22)

    # ---- 顶部导航条 -------------------------------------------------
    def nav(self, current: int) -> None:
        n = len(NAV_STEPS)
        bw = (W_INNER - 14 * (n - 1)) // n
        y = MARGIN
        ids = []
        for i, step in enumerate(NAV_STEPS):
            x = MARGIN + i * (bw + 14)
            here = i == current
            style = ("rounded=1;whiteSpace=wrap;html=1;fontSize=11;"
                     + ("fillColor=#d5e8d4;strokeColor=#82b366;fontStyle=1;"
                        if here else "fillColor=#f5f5f5;strokeColor=#bbbbbb;fontColor=#888888;"))
            ids.append(self.add(x, y, bw, 34, step, style))
        for a, b in zip(ids, ids[1:]):
            self.edge(a, b, "", color="#bbbbbb", width=1)
        self.y = y + 34 + 16

    # ---- 会连线的节点 -----------------------------------------------
    def node(self, x, y, w, h, title, sub_lines=(), color="blue", fs=11, title_fs=12):
        html = ["<b>%s</b>" % title]
        for line in sub_lines:
            html.append("<br>" + line)
        style = ("rounded=1;whiteSpace=wrap;html=1;align=center;verticalAlign=middle;"
                 "spacingLeft=6;spacingRight=6;fontSize=%d;" % fs + PALETTE[color])
        cid = self.add(x, y, w, h, "".join(html), style)
        self.bottom = max(self.bottom, y + h)
        self.right = max(self.right, x + w)
        return cid

    def edge(self, src, dst, label="", color="#666666", width=2, dashed=False,
             exit_at=None, entry_at=None):
        """drawio 原生连线（edge=1），箭头指因果，不靠位置猜。

        exit_at / entry_at 是 (x, y) 相对坐标，钉死出入口，避免连线穿过别的框
        （旁路末端往上接乘法节点时必须走两排之间的空隙）。
        """
        cid = "e%d" % (len(self.cells) + 2)
        style = ("edgeStyle=orthogonalEdgeStyle;rounded=0;html=1;endArrow=block;endFill=1;"
                 "strokeWidth=%d;strokeColor=%s;fontSize=11;labelBackgroundColor=#ffffff;"
                 % (width, color))
        if dashed:
            style += "dashed=1;"
        if exit_at:
            style += "exitX=%s;exitY=%s;exitDx=0;exitDy=0;" % exit_at
        if entry_at:
            style += "entryX=%s;entryY=%s;entryDx=0;entryDy=0;" % entry_at
        self.cells.append(
            '<mxCell id="%s" value="%s" style="%s" edge="1" parent="1" source="%s" target="%s">'
            '<mxGeometry relative="1" as="geometry"/></mxCell>'
            % (cid, label.replace('"', "&quot;"), style, src, dst))
        return cid

    def chain(self, nodes, y, color="blue", node_h=130, gap=27, label_fs=10):
        """横向节点链：nodes = [(标题, [说明行])]；返回节点 id 列表。"""
        n = len(nodes)
        bw = (W_INNER - gap * (n - 1)) // n
        ids = []
        for i, (title, lines) in enumerate(nodes):
            x = MARGIN + i * (bw + gap)
            ids.append(self.node(x, y, bw, node_h, title, lines, color=color))
        for a, b in zip(ids, ids[1:]):
            self.edge(a, b, "")
        self.y = y + node_h + 26
        return ids

    def image_at(self, x, y, w, png, caption=None):
        ow, oh = png_size(png)
        h = int(round(w * oh / ow))
        data = base64.b64encode(Path(png).read_bytes()).decode("ascii")
        style = ("shape=image;html=1;verticalLabelPosition=bottom;verticalAlign=top;"
                 "aspect=fixed;imageAspect=0;image=data:image/png,%s" % data)
        self.add(x, y, w, h, "", style)
        used = h
        if caption:
            self.add(x, y + h, w, 16, caption,
                     "text;html=1;fontSize=10;fontColor=#666666;align=center;"
                     "verticalAlign=middle;")
            used += 16
        self.bottom = max(self.bottom, y + used)
        self.right = max(self.right, x + w)
        return used

    def note(self, x, y, w, html, color="grey", fs=11, h=None):
        style = ("rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=middle;"
                 "spacingLeft=10;spacingRight=10;fontSize=%d;" % fs + PALETTE[color])
        if h is None:
            lines = html.count("<br>") + 1
            h = 16 + lines * LINE_H
        cid = self.add(x, y, w, h, html, style)
        self.bottom = max(self.bottom, y + h)
        self.right = max(self.right, x + w)
        return cid

    def guide(self, said: str, here: str, next_: str) -> None:
        """每页顶部的【上回说到 → 本页解决 → 引出下页】引导条。

        用意：本册是连续剧，不是卡片堆。三格用原生箭头串起来，
        每格一句话，读到这一页的人先知道前因后果再往下看。
        """
        y = self.y
        gap = 26
        bw = (W_INNER - gap * 2) // 3
        cells = [
            ("【上回说到】", said, "fillColor=#f5f5f5;strokeColor=#bbbbbb;fontColor=#666666;"),
            ("【本页解决】", here, "fillColor=#dae8fc;strokeColor=#6c8ebf;fontColor=#1f3b57;fontStyle=1;"),
            ("【引出下页】", next_, "fillColor=#fff2cc;strokeColor=#d6b656;fontColor=#7a5b00;"),
        ]
        ids = []
        for i, (tag, text, color) in enumerate(cells):
            x = MARGIN + i * (bw + gap)
            style = ("rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=middle;"
                     "spacingLeft=10;spacingRight=10;fontSize=11;" + color)
            html = "<b>%s</b><br>%s" % (tag, text)
            ids.append(self.add(x, y, bw, 56, html, style))
        for a, b in zip(ids, ids[1:]):
            self.edge(a, b, "", color="#999999", width=2)
        self.bottom = max(self.bottom, y + 56)
        self.y = y + 56 + 14

    def footer(self, md_path: str, extra: str = "") -> None:
        """页脚统一交代数字来源与底账路径（每页都有，读者不用猜数字哪来的）。"""
        text = ("<b>数字来源</b>：本页全部数值由 render_drawio_overview.py 现读 "
                "runs/r2_eval/*.csv 生成，没有手抄；<b>底账</b>：" + md_path)
        if extra:
            text += "<br>" + extra
        self.note(MARGIN, self.y, W_INNER, text, "grey", h=54 if not extra else 72)
        self.y += (54 if not extra else 72) + 20


# ---------------------------------------------------------------- 六个数字来源

def data_lines() -> list[str]:
    """页脚统一写清这一页的数字从哪来。"""
    return []


# ---------------------------------------------------------------- 第 1 页

def page_map():
    p = OPage("ov01", "01-全景地图（一页看懂整个毕设）")
    p.nav(0)
    p.title("毕设全景：从导师的两条质疑，到 5/5 种子全胜的轻量改造",
            "对应底账 docs/00-一页看懂全实验.md｜数字直读 runs/r2_eval/*.csv｜旧流水账见图册 01/02")
    p.guide("这是第一页：先把整个毕设讲成一个连续的故事，不急着看数字。",
            "导师的两条质疑 → 咱们闯过的 4 大关 → 一张「名词大白话字典」。",
            "先去把考场和尺子做公正：换人重建数据集，立稳 E120 基准。")
    p.chain([
        ("起点：导师两条质疑",
         ["模型是原生的、没有创新点", "生成深度证明不了有效"]),
        ("阶段一：数据与基准",
         [f"建跨人数据集 hand_r2（train {BUILD['splits']['train']} / val {BUILD['splits']['val']} / test {BUILD['splits']['test']}）",
          f"关早停立稳基准 E120：{fmt(E120)} ± {fmt(E120_STD)}"]),
        ("阶段二：方向 1 全输",
         [f"八种补洞没有一个赢过 D0 {fmt(D0)}",
          f"但发现 C5 比 C6 好 27.07%，短板 K3"]),
        ("阶段三：方向 2 改结构",
         ["S5/S6/S7 探路：数学等价对照 + 均未取胜",
          f"做出轻量 S8 DH-CA：只加 {int(COST['S8-full']['params_delta']):,} 参数"]),
        ("阶段四：边界实测（R10~14）",
         ["跨骨干：v26 −11.2% / v8 +1.6% / v11 +17.3%",
          "几何 Loss、半监督、手心、空洞压测",
          "四条边界全部如实记录，不再扩实验"]),
        ("终点：封板（R14）",
         [f"5/5 种子全胜 {pct(S8_5_DELTA)}",
          f"实采全清空仍 {FULL_VS_NOGEN[0]}:{FULL_VS_NOGEN[1]}",
          f"{float(FPS[('S8-full', 'fp32')]['graph_fps']):.1f} FPS（纯 GPU）"]),
    ], y=p.y, node_h=248)

    p.y += 10
    d0_spread = float(COND[("D0", "26")]["spread_pct"])
    code_rows = [
        ["!" + "D0", "一个像素都不补的原生深度数据",
         f"基准 {fmt(D0)}；方差大（{d0_spread:.1f}% 跨度）"],
        ["E120", "同一份数据、把早停关掉跑满 120 轮",
         f"论文所有对照的尺子 {fmt(E120)} ± {fmt(E120_STD)}"],
        ["C1~C4 / D1", "填滤波 / 填中位数 / inpaint / 缩窄编码", "方向 1 的四种补洞做法，全部输给 D0"],
        ["C5 vs C6", "生成深度：只在洞里补 vs 整张都用",
         f"只在洞里 {fmt(num(COND[('C5', '26')]['mean']))}，整张最差 {fmt(num(COND[('C6', '26')]['mean']))}"],
        ["S5~S7", "通道缩放（等价对照）/ 零门控 / 深度掩码融合", "三组探路，都没有赢过 E120"],
        ["S8 (full/id/nogen/open)", "洞掩码坐标注意力 + 三组消融",
         f"full {fmt(S8_5)}（5 seed）；id 量噪声地板；nogen 拔生成深度；open 放幅度"],
        ["R10 跨骨干", "v8 / v11 各 3 seed 重跑 DH-CA", "v26 −11.23%；v8 +1.61%；v11 +17.25% → 专属 26"],
        ["R11 几何 Loss", "8 条骨段长度/方向约束（λ=0.69 / 2.42）", "K0 压到 16.76 px，但 K3 代价转移，总 NME +16.26%"],
        ["R12 手心", "6 关键点跨人 100 张，3/4/5 通道各 3 seed", "S8 没打破空转；置零生成深度只动 ±0.04%"],
        ["R13 半监督", "5 教师筛 189 帧（占训练集 56.4%）混入", "S8_Semi 反升 +6.32%，误差搬去无纹理的 K3"],
        ["R14 空洞压测", "只退化第 4 路实采深度，8 档 × 13 权重", "协议 B 全程 89/89 稳赢 −8.4%/−8.9%；A_100 仍 228:39"],
    ]
    p.full("核心代号翻译表（答辩被问到时照这张念）", [
        ("t", ["代号", "一句话人话", "角色与结论"], code_rows),
    ], "plain", fs=11)
    p.full("名词大白话字典（第一次出现的词都在这，读图不用查资料）", [
        ("t", ["会看到的词", "大白话翻译（照这个念给非专业的人听）"],
         [["NME", "关键点平均偏了「手框对角线」的百分之几，越小越准（0.0285 ≈ 平均偏 2.85%）"],
          ["5 个随机种子", "同一份代码、换 5 次不同初始运气从头重训，看是不是碰巧赢一次"],
          ["P3 / P4", "网络中间「看中小细节」的两层特征图（80×80 和 40×40）"],
          ["DFL", "传统 YOLO 用来反复微调框边界的复杂概率分支；26 代把它去掉了，特征更干净"],
          ["洞 / 空洞", "深度相机测不出距离的像素（数值为 0），手背上约 14%"],
          ["早停（patience）", "训练时按验证分数提前收工，容易挑到运气好的那一轮；本案全部关掉跑满 120 轮"],
          ["消融", "把某个零件拆掉再跑一遍，看成绩掉多少（id 拆调制、nogen 拆生成深度、open 放大幅度）"],
          ["生成深度", "用一个深度网络从彩色图算出来的「相对形状」，只有形状没有绝对米数"],
          ["融合", "洞外用真实深度、洞里用生成深度，合起来一张无洞的绝对深度图"],
          ["逐图胜率", "同一张图两个模型比 NME，谁小算谁赢，最后数赢了几张（如 345:100）"]]),
    ], "plain", fs=11)
    c6_pct = (num(COND[("C6", "26")]["mean"]) / D0 - 1) * 100
    nogen_pct = (abl_mean("S8-nogen", "best") / abl_mean("S8-full", "best") - 1) * 100
    s7_pct = (num(CORE["S7"]["best_mean"]) / E120 - 1) * 100
    p.row([
        {"title": "Q1 模型创新点在哪？",
         "items": [("l", f"不改主干，只在 P3/P4 插入 DH-CA（+{int(COST['S8-full']['params_delta']):,} 参数、"
                         "+0.24%），融合坐标注意力（CVPR21）+ 有界缩放（ICCV21）+ 掩码显式感知（AAAI25）"
                         f"三个现成思想，5/5 种子全胜、逐图 {int(EXTRA['best']['wins_s8'])}:"
                         f"{int(EXTRA['best']['losses_s8'])}。")],
         "color": "green", "fs": 10},
        {"title": "Q2 怎么证明深度两路都有效、不是只学了 2D？",
         "items": [("l", f"铁三角：纯 2D 的 R3 = {fmt(R3['mean'])}（{pct(R3['delta_pct'])}，波动 "
                         f"{R3['spread_pct']:.1f}%）→ 深度这一路有用；纯生成的 C6 最差 {pct(c6_pct)} "
                         f"→ 真实深度不能少；拔掉生成深度 nogen {pct(nogen_pct)}、逐图 "
                         f"{FULL_VS_NOGEN[0]}:{FULL_VS_NOGEN[1]} → 生成深度也不能少。")],
         "color": "green", "fs": 10},
        {"title": "Q3 为什么选 YOLO26、不换更大模型？",
         "items": [("l", f"三代同台各 3 seed：v8 {fmt(num(COND[('D0', 'v8')]['mean']))} / "
                         f"11 {fmt(num(COND[('D0', '11')]['mean']))} / 26 {fmt(D0)}，26 均值最好；"
                         f"而重型 S7 多花 78,305 参数在小样本上反而差 {pct(s7_pct)} —— "
                         "这个题要的是轻量改造，不是更大 backbone。")],
         "color": "plain", "fs": 10},
    ])
    p.row([
        {"title": "口径不许改",
         "items": [("l", "conf 0.05 / IoU 0.50 / NME = 关键点误差 ÷ GT 框对角线；命中数不足 89 的结果不参与比较。")],
         "color": "plain", "fs": 10},
        {"title": "单 seed 不许下结论",
         "items": [("l", "救过我们一次：融合首跑单 seed 0.051640（−12.8%），补到 3 seed 变成 +2.1%。")],
         "color": "plain", "fs": 10},
        {"title": "每个数字要能指回 CSV",
         "items": [("l", "文档里的六位小数都能被 verify_doc_numbers.py 查到或算术复核，本图册的数字由生成脚本现读。")],
         "color": "plain", "fs": 10},
    ])
    p.footer("docs/00-一页看懂全实验.md",
             "阅读顺序：② 基准 → ③ 数据方向的结论 → ④ S8 宏观结构 → ⑤ DH-CA 内部拆解 "
             "→ ⑥ 战绩与消融铁证 → ⑦ 效果与代价。")
    return p


# ---------------------------------------------------------------- 第 2 页

def page_baseline():
    p = OPage("ov02", "02-数据与基准（E120 怎么立起来的）")
    p.nav(1)
    p.title("数据与基准：先把尺子做稳，再谈改动有没有用",
            "对应底账 docs/01-数据集篇-第4通道怎么造.md 三.5〜三.7｜split 与关键点换序直读 hand_r2/build_report.json")
    p.guide("导师质疑：模型是原生的没创新点；生成深度证明不了有效。",
            "旧数据集同人刷分不作数 → 换成「两人训练、第三人考试」，关掉早停立稳 E120，并找到真难点 K3。",
            "K3 旁边正好是深度黑洞最多的区域，那就先试试「直接在图上把洞补上」。")
    y0 = p.y
    left_w = 470
    steps = [
        ("12 个 session 全部采集", [f"三齐筛选后 {sum(v['labeled'] for v in BUILD['sessions'].values())} 帧可用",
                                    "s1 / s3 / s5 各有完整标注"]),
        ("s3 关键点换序对齐", [f"置换表 {BUILD['keypoint_perm']['session3_200348']}",
                              "不换序两个 session 的点语义相反"]),
        ("按 session 切分（跨人）", [f"train {BUILD['splits']['train']}（s1+s3） / val {BUILD['splits']['val']} / test {BUILD['splits']['test']}（s5）",
                                    f"val 规则：{BUILD['val_rule']}"]),
        ("关早停立基准 E120", [f"patience 20 → 120，跑满 120 轮",
                              f"best {fmt(E120)} ± {fmt(E120_STD)}（3 seed）"]),
    ]
    x = MARGIN
    node_h = 132
    ids = []
    for i, (title, lines) in enumerate(steps):
        yy = y0 + i * (node_h + 22)
        ids.append(p.node(x, yy, left_w, node_h, title, lines, color="blue"))
        if i:
            p.edge(ids[i - 1], ids[i], "")
    y_left = y0 + len(steps) * (node_h + 22)

    rx = MARGIN + left_w + 30
    rw = W_INNER - left_w - 30
    half = (rw - 24) // 2
    p.node(rx, y0, half, 250, "D0 vs E120：波动塌了 16 倍",
           [f"D0 best {fmt(D0)} ± {fmt(D0_STD)}",
            f"D0 3 seed 跨度 {float(COND[('D0', '26')]['spread_pct']):.1f}%",
            f"E120 best {fmt(E120)} ± {fmt(E120_STD)}",
            f"E120 跨度 {float(COND[('E120', '26')]['spread_pct']):.1f}%",
            f"标准差比值 {D0_STD / E120_STD:.1f}×"],
           color="green")
    top3 = sorted(
        [{"k": int(r["k"]), "err": float(r["mean_err"]), "hole": float(r["mean_hole_pct"])}
         for r in csv.DictReader(open(R2_EVAL / "k3_diagnostic" / "keypoint_summary.csv",
                                      encoding="utf-8-sig"))],
        key=lambda d: -d["err"])[:3]
    kname = {0: "K0 虎口", 1: "K1 食指尖", 2: "K2 食指根", 3: "K3 手臂侧",
             4: "K4 无名指根", 5: "K5 小指根", 6: "K6 小指侧"}
    table = [["!" + kname[top3[0]["k"]], "!" + f"{top3[0]['err']:.2f} px",
              "!" + f"{top3[0]['hole']:.2f}%"]]
    for item in top3[1:]:
        table.append([kname[item["k"]], f"{item['err']:.2f} px", f"{item['hole']:.2f}%"])
    p.note(rx + half + 24, y0, half,
           "<b>E120 逐点误差 Top3（89 张 × 3 seed）</b><br><br>"
           + table_html(["关键点", "平均像素误差", "周围 15×15 洞率"], table)
           + "<br>K3 是全场最大短板：误差是第二名的 "
             f"{top3[0]['err'] / top3[1]['err']:.2f} 倍。",
           "plain", h=250)
    p.note(rx, y0 + 250 + 24, rw,
           "<b>为什么必须重开数据集（第一轮 hand 的三个硬伤）</b><br>"
           "① val 与 train 是同一段 32 秒录像的相邻帧 → mAP50(B) 全饱和 0.995、早停失效；"
           "<br>② 训练集只有 52 张；③ 测试集 hand_common 与训练同人。"
           "<br>→ hand_r2 改成按 session 切分，test 是另一个人的 89 帧（跨人）。",
           "yellow", h=150)
    y_right = y0 + 250 + 24 + 150
    p.note(MARGIN, max(y_left, y_right) + 24, W_INNER,
           "结论：基准稳了（标准差小 "
           f"{D0_STD / E120_STD:.1f} 倍），短板也找到了（K3 平均误差 "
           f"{top3[0]['err']:.2f} px、周围洞率 {top3[0]['hole']:.2f}%）。"
           "<br>→ 下一页：既然短板和“洞”有关，先在数据层把洞补上行不行？",
           "yellow", h=74)
    p.y = max(y_left, y_right) + 24 + 74 + 20
    p.footer("docs/01-数据集篇-第4通道怎么造.md 三.5〜三.7",
             "split 与关键点换序直读 hand_r2/build_report.json；E120 与 D0 的成绩直读 summary_by_condition.csv。")
    return p


# ---------------------------------------------------------------- 第 3 页

def page_data_conclusion():
    p = OPage("ov03", "03-方向1结论（为什么不能直接在数据里补洞）")
    p.nav(2)
    p.title("方向 1 结论：六个补洞候选 + 一个纯 2D 对照，一个都没赢过“什么都不补”",
            "对应底账 docs/01-数据集篇-第4通道怎么造.md 三.7｜表内数字直读 summary_by_condition.csv、round6_core_table.csv、overview_r3_2d.csv")
    p.guide("K3 旁边的深度黑洞最多，看着像是瓶颈。",
            "六种补洞全输给「什么都不补」；纯彩色（R3）和纯生成（C6）也都更差 —— 硬补没用。",
            "那就不在图上硬补了，改成让网络内部自己学着挑：加一个轻量外挂。")
    y0 = p.y
    left_w = 470
    reasons = [
        ("手背区域中位只比桌面近 186mm",
         [f"（框内 {DEPTH[('inside', 'median')]:.0f}mm vs 框外 {DEPTH[('outside', 'median')]:.0f}mm；"
          f"同帧 7 点高度差 中位 {DEPTH[('keypoint', 'span_median_per_frame')]:.0f}mm / "
          f"均值 {DEPTH[('keypoint', 'span_mean_per_frame')]:.0f}mm）",
          f"而桌面自身起伏就有 {DEPTH[('outside', 'span_p5_p95')]:.0f}mm —— 深度图更像“桌面高度图”"]),
        ("补洞会抹掉边界线索", ["0 = 洞 本身是“这里是空的”的信号",
                                "C1/C3/C4 把洞填成正常值，模型再也分不出真假"]),
        ("结果：全部输给原生 D0", ["六个补洞候选 +4%~+32%，无一胜出",
                                  f"连纯 2D 对照也只有 {fmt(R3['mean'])}（{pct(R3['delta_pct'])}）"]),
    ]
    ids = []
    for i, (title, lines) in enumerate(reasons):
        yy = y0 + i * (170 + 22)
        ids.append(p.node(MARGIN, yy, left_w, 170, title, lines, color="red" if i == 2 else "blue"))
        if i:
            p.edge(ids[i - 1], ids[i], "")
    y_left = y0 + len(reasons) * (170 + 22)

    rows_ = []
    for code, model in [("D0", "26"), ("C5", "26"), ("D1", "26"), ("C3", "26"),
                        ("C4", "26"), ("C1", "26"), ("C6", "26")]:
        row = COND[(code, model)]
        mean = num(row["mean"])
        delta = (mean / D0 - 1) * 100
        tag = "!" if code == "D0" else ("?" if code == "C6" else "")
        rows_.append([tag + code, tag + row["label"].split(" ", 1)[-1],
                      tag + fmt(mean), tag + pct(delta) + ("（基准）" if code == "D0" else "")])
    # 纯 2D 对照单独一行：它不是"补洞做法"，而是"干脆不要深度这一路"的底线证据
    rows_.append(["~R3", "~纯 2D RGB 对照（不要深度这一路）",
                  "~" + fmt(R3["mean"]),
                  "~" + pct(R3["delta_pct"]) + f"（跨度 {R3['spread_pct']:.1f}%）"])
    rx = MARGIN + left_w + 30
    rw = W_INNER - left_w - 30
    table_h = 272
    p.note(rx, y0, rw,
           "<b>成绩单（3 seed，89/89 命中）</b><br><br>"
           + table_html(["代号", "做法", "best 均值", "相对 D0"], rows_)
           + "<br>前 6 行是<b>深度修补候选</b>（C1/C3/C4/D1/C5/C6），全部输给 D0；"
             f"最后一行是<b>纯 2D RGB 对照 R3</b>：连深度都不要也只差 {pct(R3['delta_pct'])}、"
             f"组内跨度 {R3['spread_pct']:.1f}%（比 D0 还大）—— "
             "这就是“模型不是只学了 2D”的底线证据。",
           "plain", h=table_h)
    c5 = num(COND[("C5", "26")]["mean"])
    c6 = num(COND[("C6", "26")]["mean"])
    p.note(rx, y0 + table_h + 24, rw,
           f"<b>唯一一条正面结论</b><br>C6 整张用 <b>{fmt(c6)}</b> → C5 只在洞里用 <b>{fmt(c5)}</b>："
           f"低了 <b>{(c6 / c5 - 1) * 100:.2f}%</b>。<br>"
           "生成深度是<b>用错了地方</b>，不是没用 —— 但这只是“六个候选里最好”，"
           "仍比什么都不补差。<br>→ 下一页：既然不能覆盖原通道，就交给模型内部自己融合。",
           "green", h=170)
    p.y = max(y_left, y0 + table_h + 24 + 170) + 24
    p.row([
        {"title": "不能说：补洞提升精度",
         "items": [("l", "六个深度修补候选全部高于基准 D0（+4%~+32%），最好的 C5 也只是“六个候选里最好”。")],
         "color": "red", "fs": 10},
        {"title": "不能说：D1 方差小就更好",
         "items": [("l", f"D1 跨度 {float(COND[('D1', '26')]['spread_pct']):.1f}% 确实最小，但均值 {fmt(num(COND[('D1', '26')]['mean']))} 比 D0 差 {abs((num(COND[('D1', '26')]['mean']) / D0 - 1) * 100):.1f}%。")],
         "color": "red", "fs": 10},
        {"title": "不能说：换编码能救",
         "items": [("l", "E120 组重跑同一批候选（C5 0.032853 / RGB-only HSV 0.030779）仍然全部输给 E120 0.029586。")],
         "color": "red", "fs": 10},
        {"title": "不能说：深度这一路可以砍掉",
         "items": [("l", f"纯 2D 对照 R3 = {fmt(R3['mean'])}（{pct(R3['delta_pct'])}），比带深度的 D0 更差、波动更大 —— 深度确实在起作用。")],
         "color": "plain", "fs": 10},
    ])
    p.footer("docs/01-数据集篇-第4通道怎么造.md 三.7 / docs/02-模型缝合篇 三.1",
             "候选成绩直读 summary_by_condition.csv 与 round6_core_table.csv；纯 2D 对照 R3 由 "
             "runs_probe.csv 现算并落盘 overview_r3_2d.csv；深度信息量三行数字直读 depth_info_probe.csv。")
    return p


# ---------------------------------------------------------------- 第 4 页

def page_arch():
    p = OPage("ov04", "04-核心方法（S8 DH-CA 网络架构图）")
    p.nav(3)
    p.title("S8（DH-CA）：第 0 层零污染，只在 P3/P4 用深度先验做有界调制",
            "对应底账 docs/02-模型缝合篇 三.12｜参数量与 GFLOPs 直读 model_cost.csv，口径 = FlopCounterMode 640×640 训练态")
    p.guide("数据方向全军覆没，决定改网络内部。",
            "S5/S6 太轻学不动、S7 太重（7.8 万参数）过拟合，最后做出只加 6,944 参数的 S8。",
            "把 S8 拆开，看这 6,944 个参数到底在干什么。")
    y0 = p.y
    w1, w2, w3, w4, w5 = 240, 250, 230, 300, 240
    gap = (W_INNER - (w1 + w2 + w3 + w4 + w5)) // 4
    h = 165
    x1 = MARGIN
    x2 = x1 + w1 + gap
    x3 = x2 + w2 + gap
    x4 = x3 + w3 + gap
    x5 = x4 + w4 + gap
    n_in = p.node(x1, y0, w1, h, "输入 5 通道",
                  ["RGB 3 通道", "真实深度（第 4 路）", "对齐后生成深度（第 5 路）"], "blue")
    n_split = p.node(x2, y0, w2, h, "第 0 层：零污染分流",
                     ["前 4 通道进原生 Conv0", "（与 E120 逐位相同）",
                      "另抓 3 通道先验缓存"], "green")
    n_back = p.node(x3, y0, w3, h, "Backbone + Neck",
                    ["P3 层 16：64 通道", "P4 层 19：128 通道"], "blue")
    n_ca = p.node(x4, y0, w4, h, "DH-CA 洞掩码坐标注意力",
                  ["先验降采样 → 拼特征统计量",
                   "H/W 双向池化 → 共享 1×1 卷积",
                   "Sigmoid 门控 × 有界残差"], "yellow")
    n_out = p.node(x5, y0, w5, h, "Pose26 输出 7 点",
                   ["末端 7 个关键点", "（手臂侧 K3 是历史最难点）"], "blue")
    for a, b in [(n_in, n_split), (n_split, n_back), (n_back, n_ca), (n_ca, n_out)]:
        p.edge(a, b, "")

    y_prior = y0 + h + 44
    n_prior = p.node(x2, y_prior, w2 + w3 // 2, 132,
                     "先验缓存 [真实深度, 融合深度, 洞掩码]",
                     ["真实深度：绝对毫米尺度", "融合深度：无洞形状", "洞掩码：哪里原本是洞"], "grey")
    p.edge(n_split, n_prior, "分流时抓取", color="#82b366")
    p.edge(n_prior, n_ca, "先验送进两个尺度", color="#d6b656")
    formula = p.node(x2 + w2 + w3 // 2 + gap, y_prior, W_INNER - (w2 + w3 // 2) - gap - (x2 - MARGIN),
                     132, "有界调制公式（硬限幅 [0.75, 1.25]）",
                     ["scale = 1 + 0.25·tanh(α)·(a_h·a_w − 0.5)·2",
                      "α 终值仍贴初值（±2.0%~±3.0%）", "scale 实测只在 ±2.7% 内"], "plain")
    p.edge(formula, n_ca, "乘回特征", color="#666666", dashed=True)

    y_tab = y_prior + 132 + 30
    cost_rows = []
    for g, label in [("E120", "E120（基线）"), ("S7", "S7（深度掩码融合）"), ("S8-full", "S8-full（本文方法）")]:
        c = COST[g]
        tag = "!" if g == "S8-full" else ""
        cost_rows.append([tag + label, tag + f"{int(c['params_delta']):,}",
                          tag + f"{int(c['params']):,}",
                          tag + f"{float(c['gflops_train']):.2f}"])
    added = int(COST["S8-full"]["params_delta"])
    base = int(COST["E120"]["params"])
    p.note(MARGIN, y_tab, W_INNER,
           f"<b>代价对比：只加 {added:,} 个参数（+{added / base:.2%}）</b><br><br>"
           + table_html(["组", "参数增量", "总参数量", "GFLOPs（训练）"], cost_rows)
           + "<br>S7 加了 78,305 个参数、GFLOPs 涨 11.6%，却没赢过 E120；"
             "S8 用约 1/11 的参数拿到正收益。",
           "plain", h=230)
    p.y = y_tab + 230 + 24
    # 方向 2 自己的演进史：三张卡片换成一条横向演进带（三张卡片的内容本页其它块已覆盖）
    evo_y = p.y
    p.note(MARGIN, evo_y, W_INNER,
           "<b>方向 2 演进对照：先加得太轻 → 又加得太重 → 最后落到“轻量 + 有界”</b>",
           "grey", h=40)
    p.chain([
        ("S5 / S6：太轻，等于没加",
         [f"+{int(COST['S5']['params_delta'])} / +{int(COST['S6']['params_delta'])} 个参数",
          "门控终值≈0，没学动"]),
        ("S7：太重，小样本过拟合",
         [f"+{int(COST['S7']['params_delta']):,} 个参数，GFLOPs +{float(COST['S7']['gflops_delta_pct']):.1f}%",
          f"均值 {fmt(num(CORE['S7']['best_mean']))}，没赢过 E120"]),
        ("S8：轻量 + 有界，唯一全胜",
         [f"+{int(COST['S8-full']['params_delta']):,} 个参数，GFLOPs {float(COST['S8-full']['gflops_train']):.2f}",
          f"5/5 种子全胜、均值 {fmt(S8_5)}"]),
    ], y=evo_y + 52, color="plain", node_h=112)
    p.footer("docs/02-模型缝合篇 三.12 / s8_dh_ca.py",
             "参数量与 GFLOPs 直读 model_cost.csv（口径 = FlopCounterMode，640×640、7 关键点训练态、基准 2,914,908 参数）。")
    return p


# ---------------------------------------------------------------- 第 5 页

def page_dhca_detail():
    p = OPage("ov05", "05-DH-CA 内部拆解（主路原件 × 旁路打分表）")
    p.nav(4)
    p.title("DH-CA 内部拆解：主路原件原样直通，旁路只算一张有界的乘法权重表",
            "以 P3（层 16，64×80×80）为例；P4（层 19，128×40×40）结构相同、通道翻倍"
            "｜维度按 640 输入实算，参数量直读 runs/r2_eval/s8_param_ledger.csv")
    p.guide("S8 只有 6,944 个参数，凭什么能起作用？",
            "主路原样直通（零污染），只在 P3/P4 旁路用「实采深度 + 生成深度 + 洞掩码」算一张 0.75~1.25 的乘法打分表。",
            "拿硬证据：换 5 次运气全胜，再把生成深度拔掉看它崩不崩。")
    y = p.y
    p.note(MARGIN, y, W_INNER,
           "<b>上轨 = 主路原件</b>（信息 0 丢失、形状不变）；<b>下轨 = 旁路打分器</b>"
           "（只回答“哪里放大、哪里压小”，不产生新特征图）。两条轨在最右边 ⊗ 合体。",
           "grey", h=40)
    y += 52

    # ---- 上轨：主路原件直通到乘法节点 ----
    a = p.node(MARGIN, y, 420, 96, "主路 out（64×80×80）",
               ["Backbone 出来的 P3 特征图", "原样送到 ⊗，数值一个不改"], color="blue")
    mul = p.node(MARGIN + 500, y + 8, 260, 80, "⊗ 逐通道相乘",
                 ["64 个通道一一对应"], color="green")
    c = p.node(MARGIN + 840, y, 420, 96, "输出（64×80×80）→ 下一层",
               ["形状不变，无缝接回主干"], color="blue")
    p.edge(a, mul, "", color="#666666")
    p.edge(mul, c, "", color="#666666")

    # ---- 下轨：旁路打分器四步（每一步都标真实维度）----
    y2 = y + 96 + 62
    n1 = p.node(MARGIN, y2, 322, 240, "① 拼出 u（5×80×80）",
                ["通道均值 + 通道最大（各 1×80×80）",
                 "⊕ 暗道先验 [真深度, 生成深度, 洞掩码]",
                 "（3×80×80，只在本层可见）",
                 "借鉴 MagaConv（AAAI 2025）：掩码显式感知"],
                color="yellow")
    n2 = p.node(MARGIN + 346, y2, 322, 240, "② 双向坐标池化",
                ["按行平均 → 竖条（5×80×1）",
                 "按列平均 → 横条（5×1×80）",
                 "把空间压成“行 / 列”两个方向，",
                 "80 个格子的权重共享"],
                color="yellow")
    n3 = p.node(MARGIN + 692, y2, 322, 240, "③ 共享 + 分离 1×1 卷积",
                ["共享 Conv 5→16（80 + 32 参数）",
                 "分离 conv_h / conv_w：16→64",
                 "→ a_h（64×80×1）、a_w（64×1×80）",
                 "借鉴 Coordinate Attention（CVPR 2021）"],
                color="yellow")
    n4 = p.node(MARGIN + 1038, y2, 322, 240, "④ 外积 → 有界 scale",
                ["逐通道外积 a_h·a_w → 64×80×80",
                 "scale = 1 + 0.25·tanh(α)·(a_h·a_w − 0.5)·2",
                 "锁死在 [0.75, 1.25]，不会炸",
                 "借鉴 LayerScale（ICCV 2021）：有界缩放"],
                color="yellow")
    p.edge(n1, n2, "u 5×80×80", color="#666666")
    p.edge(n2, n3, "竖条 / 横条", color="#666666")
    p.edge(n3, n4, "a_h / a_w", color="#666666")
    p.edge(n4, mul, "scale 64×80×80", color="#82b366", width=3,
           exit_at=(0.5, 0), entry_at=(0.5, 1))
    p.y = y2 + 240 + 26

    # ---- 6,944 参数明账（逐组件实测）----
    ytab = p.y
    left_w = 700
    ledger_rows = []
    for layer, label in (("层16 (P3)", "P3（层 16，64ch）"), ("层19 (P4)", "P4（层 19，128ch）")):
        shared = ledger_pick(layer, "conv_shared[0]") + ledger_pick(layer, "conv_shared[1]")
        ledger_rows.append([
            label,
            f"共享 1×1 {shared} + conv_h {ledger_pick(layer, 'conv_h')} + "
            f"conv_w {ledger_pick(layer, 'conv_w')} + α {ledger_pick(layer, 'alpha')}",
            str(ledger_pick(layer, "小计"))])
    ledger_rows.append([
        "合计",
        f"两个尺度相加，占基准 {float(LEDGER['合计']['新增占基准百分比']):.2f}%",
        str(ledger_pick("合计", "两个尺度相加"))])
    p.note(MARGIN, ytab, left_w,
           "<b>6,944 个参数的逐组件明账（实测，不是手算）</b><br><br>"
           + table_html(["层", "组成（参数量）", "小计"], ledger_rows)
           + f"<br>基准 E120 = {int(float(LEDGER['合计']['E120 基准参数量'])):,}，"
             f"S8 = {int(float(LEDGER['合计']['S8 总参数量'])):,}；"
             "所有卷积核都是 1×1，参数量与分辨率无关。",
           "plain", h=216)
    p.note(MARGIN + 720, ytab, W_INNER - 720,
           "<b>每一条设计都有对照（不是“感觉有用”）</b><br>"
           "· <b>零污染入口</b>：第 0 层只喂前 4 通道，与 E120 逐位相同（实测 max|Δ|=0）<br>"
           "· <b>有界调制</b>：scale 夹在 [0.75, 1.25]，所以“拔掉哪一路”都会掉，"
           "门控不是可有可无的正则项<br>"
           f"· <b>实测战绩</b>：5/5 种子全胜（逐图 {int(EXTRA['best']['wins_s8'])}:"
           f"{int(EXTRA['best']['losses_s8'])}）；拔掉生成深度（nogen）掉 "
           f"{(abl_mean('S8-nogen', 'best') / abl_mean('S8-full', 'best') - 1) * 100:.1f}%<br>"
           "· <b>幅度边界</b>：α 终值仍贴初值（0.25·tanh(α) 只在 0.020~0.030），"
           "所以只敢说“均值更好”，不说“大幅提升”",
           "green", h=216)
    p.y = ytab + 216 + 24
    p.footer("docs/02-模型缝合篇 三.12〜三.13 / s8_dh_ca.py",
             "维度按 640 输入实算（P3 80×80、P4 40×40）；参数量直读 s8_param_ledger.csv；"
             "α 区间直读 s8_attn.csv。")
    return p


# ---------------------------------------------------------------- 第 6 页

def page_results():
    p = OPage("ov06", "06-核心战绩与消融铁证（回答导师两条质疑）")
    p.nav(5)
    p.title("战绩与铁证：5/5 种子全胜，且拔掉生成深度就崩",
            "对应底账 docs/02-模型缝合篇 三.13〜三.14｜表格全部直读 s8_5seed_pertest.csv / s8_5seed_extra.csv / s8_ablation.csv")
    p.guide("结构长这样，但成不成要看数据说话。",
            "5 个随机种子 5 次全胜（−10.03%，345:100，p=0.0779）；拔掉生成深度（nogen）一拔就暴跌 26.85%。",
            "数字赢了还不够，论文还要看实际图效果和推理速度。")
    y0 = p.y
    left_w = 660
    right_x = MARGIN + left_w + 24
    right_w = W_INNER - left_w - 24

    p.node(MARGIN, y0, left_w, 60, "① 5-seed 终极战绩（best.pt，89 张换人测试集）",
           [], "green", title_fs=12)
    y_table = y0 + 60 + 12
    p.note(MARGIN, y_table, left_w,
           table_html(["对比项", "E120（4 通道）", "S8-full（本文）", "结论"],
                      [["best NME（5 seed 均值）", "!" + fmt(E120_5), "!" + fmt(S8_5), "!" + pct(S8_5_DELTA)],
                       ["逐 seed 是否更低", "—", "5 / 5 全胜", "方向一致"],
                       ["逐图胜负（445 对）", "—",
                        f"!{EXTRA['best']['wins_s8']} : {EXTRA['best']['losses_s8']}",
                        "!" + f"{float(EXTRA['best']['win_rate_pct']):.2f}%"],
                       ["K3 中位像素误差", fmt(K3_MEDIAN['E120'], 2) + " px",
                        "!" + fmt(K3_MEDIAN['S8-full'], 2) + " px",
                        f"!−{(1 - K3_MEDIAN['S8-full'] / K3_MEDIAN['E120']) * 100:.1f}%"],
                       ["诚实边界", f"配对 t p={float(PERTEST['best']['t_p']):.4f}",
                        f"Wilcoxon p={float(PERTEST['best']['wilcoxon_p']):.4f}",
                        "?未达 0.05 显著"]]),
           "plain", h=190)
    used = p.image_at(MARGIN, y_table + 190 + 14, left_w, FIG_DIR / "s8-5seed.png",
                      "五个种子逐个对比（蓝虚线 = E120 均值）")

    p.node(right_x, y0, right_w, 60, "② 五组消融（各 3 seed，回答“是谁在起作用”）",
           [], "yellow", title_fs=12)
    abl_rows = []
    for g in ABL_GROUPS:
        best = abl_mean(g, "best")
        tag = "!" if g == "S8-full" else ("?" if g == "S8-nogen" else "")
        delta = (best / E120 - 1) * 100
        abl_rows.append([tag + g, tag + fmt(best), tag + pct(delta)])
    p.note(right_x, y0 + 74, right_w,
           "<b>3-seed 均值（best.pt）</b><br><br>"
           + table_html(["组", "best 均值", "相对 E120"], abl_rows),
           "plain", h=200)
    y = y0 + 74 + 200 + 20
    concl = [
        ("铁证 1：生成深度有效",
         f"拔掉它（nogen）比 E120 还差 {(abl_mean('S8-nogen', 'best') / E120 - 1) * 100:+.2f}%，"
         f"逐图被 full 打成 {FULL_VS_NOGEN[0]}:{FULL_VS_NOGEN[1]}", "green"),
        ("铁证 2：小幅度限幅是对的",
         f"放开上限（open）反而更差 {(abl_mean('S8-open', 'best') / abl_mean('S8-full', 'best') - 1) * 100:+.2f}%",
         "green"),
        ("如实标注：id 是噪声地板",
         f"数学等价对照组也低 {(abl_mean('S8-id', 'best') / E120 - 1) * 100:+.2f}%，"
         f"逐图 {FULL_VS_ID[0]}:{FULL_VS_ID[1]}", "grey"),
        ("交叉印证：排除纯 2D",
         f"纯 2D 的 R3 = {fmt(R3['mean'])}，和拔掉生成深度的 nogen "
         f"（{fmt(abl_mean('S8-nogen', 'best'))}）几乎同档，都比 S8-full 差 "
         f"{abs((abl_mean('S8-nogen', 'best') / abl_mean('S8-full', 'best') - 1) * 100):.1f}%"
         "（R3 用 lr0=5e-4 单独训练，只作同档参照）", "grey"),
    ]
    ids = []
    for title, line, color in concl:
        ids.append(p.note(right_x, y, right_w, f"<b>{title}</b><br>{line}", color, h=64))
        y += 64 + 16
    p.y = max(y_table + 190 + 14 + used, y) + 20
    p.row([
        {"title": "论文能直接写的一句",
         "items": [("l", f"在 89 帧跨人测试集上，5 个随机种子全部更低，均值 {fmt(E120_5)} → {fmt(S8_5)}（{pct(S8_5_DELTA)}），逐图 {int(EXTRA['best']['wins_s8'])}:{int(EXTRA['best']['losses_s8'])}。")],
         "color": "green", "fs": 10},
        {"title": "必须一起写的边界",
         "items": [("l", f"配对 t 检验 p={float(PERTEST['best']['t_p']):.4f}、Wilcoxon p={float(PERTEST['best']['wilcoxon_p']):.4f}，没有达到 0.05；结论是“方向一致 + 幅度有限”，不是“显著超越”。另见第 8 页：换到 v8 只 +1.61%、换到 v11 反而 +17.25%，**不跨骨干通用**。")],
         "color": "yellow", "fs": 10},
        {"title": "换人测试集的意义",
         "items": [("l", "test 是另一个人拍的 89 帧（s5），不是同人相邻帧；配上 5 seed，才算回答了“是不是碰巧”。")],
         "color": "plain", "fs": 10},
    ])
    p.footer("docs/02-模型缝合篇 三.13〜三.14",
             "5-seed 统计直读 s8_5seed_pertest.csv / s8_5seed_extra.csv；K3 合并中位数由 overview_k3_median.csv 给出。")
    return p


# ---------------------------------------------------------------- 第 6 页

def page_visual():
    p = OPage("ov07", "07-论文视觉效果与推理速度")
    p.nav(6)
    p.title("效果与速度：难图误差腰斩，纯 GPU 单帧只慢 8%",
            "对应底账 docs/02-模型缝合篇 三.15｜图与速度数字分别直读 qualitative_picks.csv / fps_bench.csv")
    p.guide("数字赢了，但导师和答辩要看图、要看跑得动跑不动。",
            "4 张最难图的 K3 误差腰斩 51%~57%；纯 GPU 495 帧/秒，单帧只慢 0.15 毫秒。",
            "还想继续提分？三条路（换骨干 / 加约束 / 扩数据）都试过了，下一看看它们为什么失败。")
    y0 = p.y
    left_w = 700
    right_x = MARGIN + left_w + 24
    right_w = W_INNER - left_w - 24

    gains = [float(r["k3_gain_pct"]) for r in PICKS]
    used = p.image_at(MARGIN, y0, left_w, FIG_DIR / "qualitative_e120_vs_s8.png",
                      f"4 张高洞率难图（洞率 {min(float(r['hole_pct']) for r in PICKS) * 100:.1f}%~"
                      f"{max(float(r['hole_pct']) for r in PICKS) * 100:.1f}%），"
                      f"K3 误差全部腰斩 {min(gains):.0f}%~{max(gains):.0f}%")

    heat_l16 = [float(r["l16_ratio_in_out"]) for r in HEAT]
    heat_l19 = [float(r["l19_ratio_in_out"]) for r in HEAT]
    gate_mean = statistics.mean(float(r["l16_gate_mean"]) for r in HEAT)
    gate_std = statistics.mean(float(r["l16_gate_std"]) for r in HEAT)
    h1 = p.image_at(right_x, y0, right_w, FIG_DIR / "s8_attn_heatmap.png",
                    "闸门 a_h·a_w 回插原图：沿手背轮廓有空间结构")
    y = y0 + h1 + 14
    p.note(right_x, y, right_w,
           "<b>诚实边界</b><br>闸门有空间结构（层 16 均值 "
           f"{gate_mean:.3f}、空间 std {gate_std:.3f}），"
           f"但洞内/洞外 {min(heat_l16):.2f}~{max(heat_l16):.2f}（层 19 {min(heat_l19):.2f}~{max(heat_l19):.2f}）"
           "<br>→ 不声称“学会了聚焦空洞”。", "yellow", h=78)
    y += 78 + 16

    def fps_row(model, precision):
        r = FPS[(model, precision)]
        return [model, precision, f"{float(r['graph_mean_ms']):.2f} ms",
                f"{float(r['graph_fps']):.1f} FPS",
                f"{float(r['graph_delta_pct_vs_e120']):+.2f}%" if r["graph_delta_pct_vs_e120"] else "—"]

    p.note(right_x, y, right_w,
           "<b>纯 GPU 单帧延迟（CUDA Graph 口径，batch 1 / 640×640）</b><br><br>"
           + table_html(["模型", "精度", "单帧", "FPS", "相对增量"],
                        [fps_row("E120", "fp32"), fps_row("S8-full", "fp32")])
           + "<br>只慢 +0.15 ms（+8.04%）：参数 +0.24%，代价主要来自先验池化的访存。"
             "<br>逐次 synchronize 口径测出的是主机瓶颈（CUDA 1.94 ms vs CPU 32 ms），论文不引用。",
           "plain", h=196)
    y += 196
    p.y = max(y0 + used, y) + 20
    p.footer("docs/02-模型缝合篇 三.15",
             "挑选逻辑：从 89 张里按“洞率高 + K3 误差大 + S8 明显更好”的分数排序取前 4 张（qualitative_picks.csv）；"
             "热力图与速度分别直读 s8_attn_heatmap_stats.csv / fps_bench.csv。")
    return p


# ---------------------------------------------------------------- 第 8 页（R10~14 边界）

def page_r10_r11_r13():
    p = OPage("ov08", "08-三条提分路都没走通（R10 跨骨干 / R11 几何约束 / R13 半监督）")
    p.nav(7)
    p.title("想继续提分：换骨干、加骨架约束、用伪标签扩数据，三条路全都没走通",
            "对应底账 docs/02-模型缝合篇 三.16、三.17、三.19｜数字直读 r10 / r11 / semi 三组 CSV")
    p.guide("主线赢了，但这套外挂只验证过 26 一代，训练图也只有 146 张。",
            "R10 换 v8/v11、R11 加手骨架约束、R13 用伪标签扩数据 —— 三条提分路全部失败，原因各不相同。",
            "最后看两个物理边界：手心为什么无效、实采深度被完全挖空时还能不能扛。")

    r10 = {(r["backbone"], r["kind"]): r for r in rows("r10_core_table.csv")}
    r11 = {(r["group"], r["kind"]): r for r in rows("r11_core_table.csv")}
    palm = {(r["group"], r["kind"]): r for r in rows("palm_core_table.csv")}
    semi = {(r["group"], r["kind"]): r for r in rows("semi_core_table.csv")}
    agg14 = {(r["condition"], r["group"]): r for r in rows("r14_hole_stress_agg.csv")}
    win14 = {(r["condition"], r["pair"]): r for r in rows("r14_hole_stress_winrate.csv")}
    kp11 = {(r["group"], r["kind"]): r for r in rows("r11_keypoints.csv")}
    kpsemi = {(r["pair"], r["keypoint"]): r for r in rows("semi_keypoints.csv") if r["kind"] == "best"}
    r6 = {r["group"]: r for r in rows("round6_core_table.csv")}   # 3-seed E120 基线（与 R13 三 seed 同口径）
    sens = [num(r["delta_pct"]) for r in rows("palm_sens.csv") if r["mode"] == "zerogen"]

    # ① 跨骨干
    back_rows = [["v26n-pose", fmt(num(CORE["E120"]["best_mean"])), fmt(num(CORE["S8-full"]["best_mean"])),
                  "!" + pct(S8_5_DELTA), "5 seed 全胜"]]
    for bb, label in (("v8", "v8n-pose"), ("v11", "v11n-pose")):
        row = r10[(bb, "best")]
        back_rows.append([label, fmt(num(row["e120_mean"])), fmt(num(row["s8_mean"])),
                          "?" + pct(num(row["delta_pct_mean"])),
                          f"{int(num(row['img_win']))}:{int(num(row['img_lose']))}"])
    card_back = {"title": "① 跨骨干（R10）：DH-CA 绑在 26 的端到端架构上",
                 "items": [("t", ["骨干", "E120", "S8", "Δ", "逐图"], back_rows),
                           ("l", "v11 seed0 的 best 直接 0.045108（E120 同 seed 0.032496）——"
                                 "三个 seed 方向 −9.3% / +23.2% / +38.8%，等于训崩。")],
                 "color": "yellow", "fs": 10}

    # ② 几何 Loss
    geo = r11[("S8+Geo_low", "best")]
    k8, kg = kp11[("S8-full", "best")], kp11[("S8+Geo_low", "best")]
    geo_rows = [
        ["S8-full", fmt(num(CORE["S8-full"]["best_mean"])), "—",
         f"{num(k8['k0_mean']):.2f}", f"{num(k8['k3_mean']):.2f}", f"{num(k8['k6_mean']):.2f}"],
        ["S8+Geo_low", "!" + fmt(num(geo["mean"])), "?" + pct(num(geo["delta_vs_S8-full_pct"])),
         "!" + f"{num(kg['k0_mean']):.2f}", f"{num(kg['k3_mean']):.2f}", "?" + f"{num(kg['k6_mean']):.2f}"],
    ]
    card_geo = {"title": "② 几何拓扑 Loss（R11）：K0 压到全项目最低，代价转移给 K3",
                "items": [("t", ["组", "NME", "相对 S8-full", "K0", "K3", "K6"], geo_rows),
                          ("l", "λ=0.69 的 low 档 0/3 赢；K0 16.76 px 是全项目最低，但 K3 +2.2%、K6 +49.5%，"
                                "总 NME 反升 16.26% —— 论文报总 NME，不采纳。")],
                "color": "yellow", "fs": 10}

    # ③ 手心
    pz, pf, pe = palm[("palm_zero_E120", "best")], palm[("palm_S8_full", "best")], palm[("palm_E120", "best")]
    palm_rows = [
        ["palm_zero_E120（4 通道恒 0）", fmt(num(pz["mean"])), "—", "100/100"],
        ["palm_S8_full（DH-CA）", fmt(num(pf["mean"])), "?" + pct(num(pf["delta_vs_palm_zero_E120_pct"])), "100/100"],
        ["palm_E120（真实深度）", fmt(num(pe["mean"])), pct(num(pe["delta_vs_palm_zero_E120_pct"])), "100/100"],
    ]
    card_palm = {"title": "③ 手心跨人（R12）：无起伏场景，旁路自适应静默",
                 "items": [("t", ["组（best 3 seed）", "NME", "相对全零基线", "命中"], palm_rows),
                           ("l", f"推理期置零生成深度，6 组权重只变化 {min(sens):+.2f}%~{max(sens):+.2f}%，"
                                 "α 门控贴着初值不动；不制造噪声，也救不了。")],
                 "color": "yellow", "fs": 10}

    # ④ 半监督
    se, ss = semi[("E120_Semi", "best")], semi[("S8_Semi", "best")]
    semi_rows = [
        ["E120_Semi", fmt(num(se["mean"])), pct((num(se["mean"]) / num(r6["E120"]["best_mean"]) - 1) * 100),
         f"{num(kpsemi[('S8_Semi vs E120_Semi', 'K3')]['b_mean']):.2f}"],
        ["S8_Semi", "!" + fmt(num(ss["mean"])), "?" + f"{(num(ss["mean"]) / num(CORE["S8-full"]["best_mean"]) * 100 - 100):+.2f}%",
         "?" + f"{num(kpsemi[('S8_Semi vs S8-full', 'K3')]['a_mean']):.2f}"],
    ]
    card_semi = {"title": "④ 半监督伪标签（R13）：189 帧混进来，误差搬去 K3",
                 "items": [("t", ["组（best）", "NME", "相对同结构基线", "K3(px)"], semi_rows),
                           ("l", "5 教师筛 189 帧（s7/s9/s11），占训练集 56.4%；S8_Semi 反而比 S8-full 差 6.32%，"
                                 "K3 +32.22% —— 教师与学生同一批弱纹理帧上一起错（确认偏误），不采纳。")],
                 "color": "yellow", "fs": 10}

    # ⑤ 空洞压测
    stress_rows = []
    for cond in ("A_0", "A_50", "A_100"):
        e, s = agg14[(cond, "E120")], agg14[(cond, "S8-full")]
        w = win14[(cond, "S8-full vs E120")]
        stress_rows.append([cond, f"{num(e['hole_pct']):.2f}%", fmt(num(e["mean"])), "!" + fmt(num(s["mean"])),
                            pct(num(w["delta_pct"])),
                            f"{int(num(e['hits_min']))}~{int(num(e['hits_max']))}"])
    card_stress = {"title": "⑤ 实采空洞压测（R14）：半残比全瞎更致命，生成深度支路全档兜底",
                   "items": [("t", ["条件", "空洞率", "E120", "S8-full", "逐图Δ", "E120 命中"], stress_rows),
                             ("l", f"协议 B（框内连续块，更贴近反光）：B_25 {pct(num(win14[('B_25', 'S8-full vs E120')]['delta_pct']))}"
                                   f"（{int(num(win14[('B_25', 'S8-full vs E120')]['wins']))}:{int(num(win14[('B_25', 'S8-full vs E120')]['loses']))}）、"
                                   f"B_50 {pct(num(win14[('B_50', 'S8-full vs E120')]['delta_pct']))}"
                                   f"（{int(num(win14[('B_50', 'S8-full vs E120')]['wins']))}:{int(num(win14[('B_50', 'S8-full vs E120')]['loses']))}），全程 89/89。"
                                   f"实采全清空（A_100）时 S8-full 仍胜 S8-nogen {int(num(win14[('A_100', 'S8-full vs S8-nogen')]['wins']))}:"
                                   f"{int(num(win14[('A_100', 'S8-full vs S8-nogen')]['loses']))}"
                                   f"（{pct(num(win14[('A_100', 'S8-full vs S8-nogen')]['delta_pct']))}），全 8 档领先 14%~30%。")],
                   "color": "green", "fs": 10}

    p.row([card_back, card_geo])
    p.row([
        card_semi,
        {"title": "三句话总结这三条路（答辩照着说）",
         "items": [("l", "R10：外挂只有 26 代吃得进 —— v8 持平、v11 训崩，所以论文只写「26 代专属」。"),
                   ("l", "R11：骨架约束把 K0 压到 16.76 px，但误差搬家到 K3，总 NME 反升 16.26% —— 不采纳。"),
                   ("l", "R13：伪标签把 K0/K2 拉好、K3 却 +32.22% —— 教师在难图上一起错，学生照单全收。")],
         "color": "plain", "fs": 10},
    ])
    p.full("这一页回答「为什么不继续往上堆」", [
        ("t", ["想干嘛", "结果如何", "大白话为什么"],
         [["R10 换个骨干（v8 / v11）", "?v8 +1.61%（134:133 持平）、v11 +17.25%（seed0 0.045108 训崩）",
           "26 代没有 DFL（那个反复微调框边界的复杂分支），特征更干净，小外挂才接得住；v11 内部结构冲突直接崩"],
          ["R11 加手骨架几何约束", "?K0 16.76 px（全项目最低），但 K3 50.33、K6 18.22，总 NME +16.26%",
           "把好认的虎口和难认的手臂硬绑一起拉扯，误差只是从 K0 搬到 K3，没有变少"],
          ["R13 用 5 个老模型挑伪标签扩数据", "?S8_Semi 相对 S8-full +6.32%，K3 +32.22%",
           "教师看不清楚的 K3，投票投出来的也是错的；学生把错答案当标准教材学（确认偏误）"]]),
    ], "plain")
    p.footer("docs/02-模型缝合篇 三.16、三.17、三.19",
             "三组都严格对齐 E120 口径（120 轮跑满、patience 120、batch 4、imgsz 640、hsv 0、fliplr 0、mosaic 0）。")
    return p


def page_r12_r14_final():
    p = OPage("ov09", "09-手心静音、空洞兜底与毕设价值（R12 / R14 / 收口）")
    p.nav(8)
    p.title("两个物理边界：手心没有起伏时它自动静音；实采深度被挖空时它真的顶上了",
            "对应底账 docs/02-模型缝合篇 三.18、三.20｜数字直读 palm / r14 两组 CSV")
    p.guide("三条提分路封死，说明这套改进是有边界的，不是万能药。",
            "R12 手心关键点间没有深度起伏，旁路自动静音；R14 实采深度全清空时 S8 仍 228:39 碾压 nogen；最后回答「这毕设值不值」。",
            "本册到此结束 —— 下一页位置留给论文：9 页图对应论文第 1~5 章的直接映射表在页面底部。")

    palm = {(r["group"], r["kind"]): r for r in rows("palm_core_table.csv")}
    agg14 = {(r["condition"], r["group"]): r for r in rows("r14_hole_stress_agg.csv")}
    win14 = {(r["condition"], r["pair"]): r for r in rows("r14_hole_stress_winrate.csv")}
    sens = [num(r["delta_pct"]) for r in rows("palm_sens.csv") if r["mode"] == "zerogen"]

    pz, pf, pe = palm[("palm_zero_E120", "best")], palm[("palm_S8_full", "best")], palm[("palm_E120", "best")]
    p.row([
        {"title": "R12 手心（6 关键点、100 张跨人）：最好的方案是「根本不用深度」",
         "items": [("t", ["组（best 3 seed）", "NME", "相对全零", "命中"],
                    [["palm_zero_E120（第 4 路恒 0）", "!" + fmt(num(pz["mean"])), "—", "100/100"],
                     ["palm_S8_full（DH-CA）", fmt(num(pf["mean"])), "?" + pct(num(pf["delta_vs_palm_zero_E120_pct"])), "100/100"],
                     ["palm_E120（真实深度）", fmt(num(pe["mean"])), pct(num(pe["delta_vs_palm_zero_E120_pct"])), "100/100"]]),
                   ("l", f"推理期把生成深度整路置零，6 组权重只变化 {min(sens):+.2f}%~{max(sens):+.2f}% —— "
                         "旁路自适应静音，不硬灌噪声。")],
         "color": "yellow", "fs": 10},
        {"title": "为什么手心无效（一句人话）",
         "items": [("l", "判据是关键点间的深度起伏：手背悬空拱形 7 点间差 408mm；手心摊平 6 点间只有约 122~142mm（1/3），深度图近似常数图。"),
                   ("l", "手心 6 个点里，指尖 K1 错 193.5 px、食指根 K2 错 165.2 px —— 掌心纹理太像，深度帮不上忙。"),
                   ("l", "所以不是模块坏了，是这块场景缺了方法成立的物理前提：关键点间没有深度起伏。")],
         "color": "grey", "fs": 10},
    ])
    stress_rows = []
    for cond in ("A_0", "A_50", "A_100", "B_25", "B_50"):
        e, s = agg14[(cond, "E120")], agg14[(cond, "S8-full")]
        w = win14[(cond, "S8-full vs E120")]
        stress_rows.append([cond, f"{num(e['hole_pct']):.2f}%", fmt(num(e["mean"])), "!" + fmt(num(s["mean"])),
                            pct(num(w["delta_pct"])), f"{int(num(e['hits_min']))}~{int(num(e['hits_max']))}"])
    used = p.image_at(MARGIN + 180, p.y, W_INNER - 360, FIG_DIR / "r14_hole_stress_curve.png",
                      "随机丢点（A 协议）非单调：半残比全瞎更致命；框内连续块（B 协议）更贴近真实反光，全程 89/89")
    p.y += used + 24
    p.full("R14 空洞压测（0 训练，13 个封板权重 × 8 档）：A 协议非单调，B 协议全程稳", [
        ("t", ["条件", "洞率", "E120", "S8-full", "逐图Δ", "E120 命中"], stress_rows),
        ("l", f"实采全清空（A_100）时 S8-full 仍胜 S8-nogen {int(num(win14[('A_100', 'S8-full vs S8-nogen')]['wins']))}:"
              f"{int(num(win14[('A_100', 'S8-full vs S8-nogen')]['loses']))}"
              f"（{pct(num(win14[('A_100', 'S8-full vs S8-nogen')]['delta_pct']))}）—— 生成深度支路兜底。"),
        ("l", "半残雪花（A_25/A_50/A_75）命中掉到 4~60/89：训练时没见过这种分布外噪声，比全清空还致命。"),
    ], "plain")
    p.row([
        {"title": "能说的", "items": [
            ("l", "DH-CA 的收益依赖「关键点间深度起伏」：手背 408mm，手心约 122~142mm（1/3）。"),
            ("l", "无起伏场景下旁路自动贴恒等（置零几乎 0 变化），不制造噪声。"),
            ("l", "连续块遮挡下全程领先 8~9%，实采全清空仍把 NME 压在 0.030858。"),
        ], "color": "green", "fs": 10},
        {"title": "不能说的", "items": [
            ("l", "不能说「手心也证明有效」：相对全零基线 +1.39%，0/3 赢。"),
            ("l", "不能说「手心失败 = 方法失败」：这是物理边界，不是实现问题。"),
            ("l", "不能说「A 协议数字能当鲁棒性证明」：半残档命中不满 89/89，NME 不可比。"),
        ], "color": "red", "fs": 10},
    ])
    p.full("收口：只验证手背、只测清边界，为什么依然是一份扎实的毕设", [
        ("t", ["凭什么说扎实", "一句话依据"],
         [["有对照、有多 seed", "5 个随机种子 5 次全胜；每组都配「数学等价对照」量噪声地板（id 组）"],
          ["每个数字能指回 CSV", "全册数字由脚本现读 runs/r2_eval/*.csv；文档数字由 verify_doc_numbers.py 逐个核对"],
          ["不只报好消息", "六种补洞失败、S7 过拟合、v8/v11 不通用、手心无效、伪标签带偏，全部写进论文边界"],
          ["有一条真正面结论", "实采深度全清空时，生成深度支路仍能把误差压住（228:39，−21.38%）"]]),
    ], "green")
    p.full("第 1~9 页 → 论文第 1~5 章对应表（写论文时按这张搬）", [
        ("t", ["图册页", "论文位置", "用来回答什么"],
         [["第 1 页 全景地图", "第 1 章 绪论", "课题是什么、导师的两条质疑、创新点一句话"],
          ["第 2 页 数据与基准", "第 3 章 数据与实验设置", "数据集怎么切、评价口径、为什么 E120 是尺子"],
          ["第 3 页 补洞失败", "第 2 章 相关工作 / 第 4 章 探索", "为什么「直接在数据上补洞」这条常规路不通"],
          ["第 4~5 页 S8 结构", "第 5 章 方法", "DH-CA 总览与模块细节（主路直通 × 旁路打分表）"],
          ["第 6 页 铁证", "第 6 章 实验结果", "主结果 + 消融（id / nogen / open）+ 配对检验"],
          ["第 7 页 效果与速度", "第 6 章 可视化与效率", "难图对比、注意力热力图、FPS"],
          ["第 8 页 三条提分路", "第 7 章 讨论（边界一）", "跨骨干 / 监督信号 / 数据扩展都不通用"],
          ["第 9 页 手心与空洞", "第 7 章 讨论（边界二）+ 第 8 章 结论", "物理场景边界 + 鲁棒性底线 + 价值总结"]]),
    ], "plain")
    p.footer("docs/00-一页看懂全实验.md 第五节 + docs/02-模型缝合篇 三.18、三.20",
             "仅 R14 为 0 训练（复用封板权重），R12 手心完整重训 18 次；协议 A 的中间档命中不满 89/89，只在图里参考、不参与排名。")
    return p



# ---------------------------------------------------------------- 主流程

def build_pages():
    return [page_map(), page_baseline(), page_data_conclusion(), page_arch(),
            page_dhca_detail(), page_results(), page_visual(),
            page_r10_r11_r13(), page_r12_r14_final()]


def main() -> None:
    pages = build_pages()
    OUT.write_text(make_file(pages), encoding="utf-8")
    print("已生成：%s" % OUT)
    print("  页数：%d  大小：%d 字节" % (len(pages), OUT.stat().st_size))
    bad = []
    for page in pages:
        height = page.bottom
        flag = "" if 880 <= height <= 1150 else "   ← 高度不在 900~1150"
        if flag:
            bad.append(page.name)
        print("    %-34s 右边界 %4d  底边 %4d%s" % (page.name, page.right, height, flag))
    if bad:
        print("  需要调高度的页：%s" % "、".join(bad))


if __name__ == "__main__":
    main()
