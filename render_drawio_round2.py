# -*- coding: utf-8 -*-
r"""把第二轮文档（docs/00、01、02）翻译成 drawio。

md 给 AI（报错原文、路径、命令），drawio 给人（结构、流向、对照，能放图就放图）。
内容全部来自 docs/ 下三篇第二轮文档，不新增数字。

产出：docs/drawio/01-数据集.drawio（方向一，11 页）
      docs/drawio/02-模型缝合.drawio（方向二，2 页）
      用户定的规矩：方向一一个文件、方向二一个文件。

用法：
    .venv/Scripts/python.exe render_drawio_round2.py
"""
import argparse
import base64
import csv
import math
import re
import struct
import sys
from pathlib import Path
from xml.sax.saxutils import escape

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
DRAWIO_DIR = REPO / "docs" / "drawio"
FIG_DIR = REPO / "docs" / "figures-r2"
R2_EVAL = REPO / "runs" / "r2_eval"
DEFAULT_OUT = DRAWIO_DIR / "01-数据集.drawio"

W_FULL = 820
GAP_X = 20
GAP_Y = 16
MARGIN = 20
FONT_PX = 5.7
LINE_H = 18
TABLE_ROW_H = 21

PALETTE = {
    "blue": "fillColor=#dae8fc;strokeColor=#6c8ebf;",
    "green": "fillColor=#d5e8d4;strokeColor=#82b366;",
    "red": "fillColor=#f8cecc;strokeColor=#b85450;",
    "yellow": "fillColor=#fff2cc;strokeColor=#d6b656;",
    "plain": "fillColor=#ffffff;strokeColor=#999999;",
    "grey": "fillColor=#f5f5f5;strokeColor=#999999;",
}


def png_size(path):
    """读 PNG 头里的宽高，用来按宽度等比算高度，不用装图像库。"""
    with open(path, "rb") as f:
        head = f.read(24)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("不是 PNG：%s" % path)
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def display_units(text):
    """CJK 记 2 个宽度单位，ASCII 记 1 个，用来估一行占多宽。"""
    n = 0
    for ch in text:
        n += 2 if ord(ch) > 0x2E80 else 1
    return n


def strip_tags(text):
    out, depth = [], 0
    for ch in text:
        if ch == "<":
            depth += 1
        elif ch == ">":
            depth = max(0, depth - 1)
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def wrapped_lines(text, inner_px):
    plain = strip_tags(text).replace("&nbsp;", " ")
    px = display_units(plain) * FONT_PX
    return max(1, math.ceil(px / max(80, inner_px)))


def table_html(headers, rows, fs=10):
    parts = ['<table border="1" cellspacing="0" cellpadding="4" '
             'style="border-collapse:collapse;font-size:%dpx">' % fs]
    parts.append('<tr style="background:#eeeeee;font-weight:bold">')
    for cell in headers:
        parts.append("<td>" + cell + "</td>")
    parts.append("</tr>")
    for row in rows:
        parts.append("<tr>")
        for cell in row:
            bg = ""
            if cell.startswith("!"):
                cell, bg = cell[1:], ' style="background:#d5e8d4"'
            elif cell.startswith("?"):
                cell, bg = cell[1:], ' style="background:#f8cecc"'
            elif cell.startswith("~"):
                cell, bg = cell[1:], ' style="background:#fff2cc"'
            parts.append("<td" + bg + ">" + cell + "</td>")
        parts.append("</tr>")
    parts.append("</table>")
    return "".join(parts)


class Page:
    """一页 = 一个阶段。块从上往下堆，高度按字数估，块之间留 GAP_Y。"""

    def __init__(self, pid, name, w_full=W_FULL, gap_y=GAP_Y,
                 margin_x=MARGIN, top=MARGIN, page_width=880):
        self.pid = pid
        self.name = name
        # 页面内宽与纵向块间距做成可调：老页面用默认值（布局逐位不变），
        # 第 5 轮新加的页按 drawio 布局标准放宽（块更宽、间距更大）。
        self.w_full = w_full
        self.gap_y = gap_y
        self.margin_x = margin_x
        self.top = top
        self.page_width = page_width
        self.cells = []
        self.y = top
        self.right = 0
        self.bottom = 0

    def add(self, x, y, w, h, value, style):
        cid = "c%d" % (len(self.cells) + 2)
        self.cells.append(
            '<mxCell id="%s" value="%s" style="%s" vertex="1" parent="1">'
            '<mxGeometry x="%d" y="%d" width="%d" height="%d" as="geometry"/></mxCell>'
            % (cid, escape(value, {'"': "&quot;"}), style, x, y, w, h))
        self.right = max(self.right, x + w)
        self.bottom = max(self.bottom, y + h)
        return cid

    def title(self, text, sub=None):
        self.add(self.margin_x, self.y, self.w_full, 32, "<b>" + text + "</b>",
                 "text;html=1;fontSize=17;align=left;verticalAlign=middle;")
        self.y += 34
        if sub:
            self.add(self.margin_x, self.y, self.w_full, 18, sub,
                     "text;html=1;fontSize=10;fontColor=#666666;align=left;verticalAlign=middle;")
            self.y += 22
        self.y += 6

    def block(self, heading, items, w=None, x=None, color="plain", fs=11):
        if x is None:
            x = self.margin_x
        w = self.w_full if w is None else w
        inner = w - 26
        html = ["<b>" + heading + "</b><br><br>"] if heading else []
        h = 16 + (LINE_H + LINE_H if heading else 0)
        for item in items:
            kind = item[0]
            if kind == "l":
                html.append(item[1] + "<br>")
                h += wrapped_lines(item[1], inner) * LINE_H
            elif kind == "gap":
                html.append("<br>")
                h += LINE_H
            elif kind == "t":
                _, headers, rows = item
                html.append(table_html(headers, rows) + "<br>")
                h += (len(rows) + 1) * TABLE_ROW_H + 8
        h += 12
        style = ("rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=top;"
                 "spacingLeft=10;spacingTop=8;fontSize=%d;" % fs + PALETTE[color])
        self.add(x, self.y, w, h, "".join(html), style)
        return h

    def row(self, blocks, color="plain"):
        n = len(blocks)
        bw = (self.w_full - GAP_X * (n - 1)) // n
        y0 = self.y
        tallest = 0
        x = self.margin_x
        for b in blocks:
            h = self.block(b["title"], b["items"], w=bw, x=x,
                           color=b.get("color", color), fs=b.get("fs", 11))
            tallest = max(tallest, h)
            x += bw + GAP_X
        self.y = y0 + tallest + self.gap_y

    def full(self, heading, items, color="plain", fs=11):
        self.y += self.block(heading, items, color=color, fs=fs) + self.gap_y

    def arrow(self, x1, y1, x2, y2):
        """两个框之间的一根箭头。用 edge 画，不用字符画。"""
        cid = "e%d" % (len(self.cells) + 2)
        self.cells.append(
            '<mxCell id="%s" style="edgeStyle=orthogonalEdgeStyle;html=1;'
            'endArrow=block;endFill=1;strokeWidth=2;strokeColor=#888888;" edge="1" parent="1">'
            '<mxGeometry relative="1" as="geometry">'
            '<mxPoint x="%d" y="%d" as="sourcePoint"/>'
            '<mxPoint x="%d" y="%d" as="targetPoint"/>'
            "</mxGeometry></mxCell>" % (cid, x1, y1, x2, y2))
        self.bottom = max(self.bottom, max(y1, y2))

    def flow(self, steps, color="blue", w=560, down=None, up=None):
        """纵向流程图：一步一个圆角框，框之间画箭头。steps = [(标题, [说明行…]), …]。"""
        x = self.margin_x + (self.w_full - w) // 2
        cx = x + w // 2
        gap = 30
        for i, (head, lines) in enumerate(steps):
            inner = w - 26
            h = 16 + LINE_H + 6
            for t in lines:
                h += wrapped_lines(t, inner) * LINE_H
            h += 8
            html = "<b>" + head + "</b><br>" + "".join(t + "<br>" for t in lines)
            c = color
            if isinstance(color, list):
                c = color[i]
            style = ("rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=top;"
                     "spacingLeft=10;spacingTop=6;fontSize=11;" + PALETTE[c])
            self.add(x, self.y, w, h, html, style)
            self.y += h
            if i < len(steps) - 1:
                label = None
                if down and i < len(down):
                    label = down[i]
                self.arrow(cx, self.y + 2, cx, self.y + gap - 2)
                if label:
                    self.add(cx + 12, self.y + 4, 260, 20, label,
                             "text;html=1;fontSize=10;fontColor=#666666;"
                             "align=left;verticalAlign=middle;")
                self.y += gap

    def hflow(self, steps, color="blue", gap=46, labels=None):
        """横向路线图：一块一步，从左到右，块之间画箭头。steps = [(标题, [说明行…]), …]。"""
        n = len(steps)
        bw = (self.w_full - gap * (n - 1)) // n
        y0 = self.y
        tallest = 0
        x = self.margin_x
        for i, (head, lines) in enumerate(steps):
            inner = bw - 18
            h = 14 + LINE_H
            for t in lines:
                h += wrapped_lines(t, inner) * LINE_H
            h += 12
            html = "<b>" + head + "</b><br>" + "".join(t + "<br>" for t in lines)
            c = color[i] if isinstance(color, list) else color
            style = ("rounded=1;whiteSpace=wrap;html=1;align=center;verticalAlign=middle;"
                     "spacingLeft=6;spacingRight=6;spacingTop=6;fontSize=10;" + PALETTE[c])
            self.add(x, self.y, bw, h, html, style)
            tallest = max(tallest, h)
            if i < n - 1:
                self.arrow(x + bw + 3, y0 + h // 2, x + bw + gap - 3, y0 + h // 2)
                if labels and i < len(labels) and labels[i]:
                    self.add(x + bw + 4, y0 + h // 2 - 10, gap - 8, 20, labels[i],
                             "text;html=1;fontSize=10;fontColor=#666666;"
                             "align=center;verticalAlign=middle;")
            x += bw + gap
        self.y = y0 + tallest + self.gap_y

    def hboxes(self, items, color="blue"):
        """一排小方块，每块一行标题 + 几行说明。items = [(标题, [说明行…]), …]。"""
        n = len(items)
        bw = (self.w_full - GAP_X * (n - 1)) // n
        y0 = self.y
        tallest = 0
        x = self.margin_x
        for head, lines in items:
            inner = bw - 20
            h = 14 + LINE_H
            for t in lines:
                h += wrapped_lines(t, inner) * LINE_H
            h += 12
            html = "<b>" + head + "</b><br>" + "".join(t + "<br>" for t in lines)
            style = ("rounded=1;whiteSpace=wrap;html=1;align=center;verticalAlign=middle;"
                     "spacingLeft=6;spacingRight=6;spacingTop=6;fontSize=11;" + PALETTE[color])
            self.add(x, self.y, bw, h, html, style)
            tallest = max(tallest, h)
            x += bw + GAP_X
        self.y = y0 + tallest + self.gap_y

    def image(self, png, caption=None, w=None):
        """嵌一张 PNG。图就是给人看的，宽度铺满，高度按原比例算。"""
        w = self.w_full if w is None else w
        png = Path(png)
        ow, oh = png_size(png)
        h = int(round(w * oh / ow))
        data = base64.b64encode(png.read_bytes()).decode("ascii")
        style = ("shape=image;html=1;verticalLabelPosition=bottom;verticalAlign=top;"
                 "aspect=fixed;imageAspect=0;image=data:image/png,%s" % data)
        cap_h = 0
        if caption:
            cap_h = 16
        self.add(self.margin_x, self.y, w, h, "", style)
        self.y += h
        if caption:
            self.add(self.margin_x, self.y, w, cap_h, caption,
                     "text;html=1;fontSize=10;fontColor=#666666;align=center;"
                     "verticalAlign=middle;")
            self.y += cap_h
        self.y += self.gap_y

    def xml(self):
        min_height = 850 if self.page_width >= 1300 else 900
        height = max(min_height, self.bottom + 60)
        return ('<diagram id="%s" name="%s"><mxGraphModel dx="1400" dy="900" grid="1" '
                'gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" '
                'page="1" pageScale="1" pageWidth="%d" pageHeight="%d" math="0" shadow="0">'
                '<root><mxCell id="0"/><mxCell id="1" parent="0"/>%s</root></mxGraphModel></diagram>'
                % (self.pid, escape(self.name, {'"': "&quot;"}), self.page_width, height,
                   "".join(self.cells)))


# ------------------------------------------------------------------ 第 1 页
def page_overview():
    p = Page("r2p00", "00-总览-第二轮怎么走")
    p.title("00 总览 · 推倒重来，只为一件事：论文能过",
            "对应文档 docs/00-约定与基准线.md｜判据是有对照、多 seed、每个数字能指回 CSV，不是 SOTA")

    p.full("老师的两条判词，决定了全部工作方向", [
        ("t", ["判词", "翻成人话", "归到哪个方向"],
         [["模型是原生的，没有创新点", "光换输入不够，得动 YOLO 本身", "方向 2：改模型结构"],
          ["生成深度证明不了有效", "别用生成深度「替代」相机，要「取长补短」", "方向 1：融合进数据"]]),
    ], "blue")

    p.hflow([
        ("建 hand_r2", ["原生 npy", "265 帧三个 session"]),
        ("基准 D0", ["8/11/26", "各 3 seed"]),
        ("数据集方向", ["C1/C3/C4/D1", "只跑 26，各 3 seed"]),
        ("六个候选全输", ["C6 最差、C5 最好", "方向 1 到此收口"]),
        ("换一把尺子", ["关掉早停重跑", "波动塌 16 倍"]),
        ("转方向 2", ["S5~S8 另有一本", "本册不再加实验"]),
    ], color=["blue", "blue", "yellow", "yellow", "green", "grey"])

    p.full("后半段补的四件事（都在本册后面几页，结论已写进文档）", [
        ("t", ["页", "做了什么", "结果"],
         [["01-关掉早停（E120）", "patience 从 20 改成 120 轮", "!标准差 0.006165 → 0.000374，塌了 16 倍"],
          ["01-E120重跑C5", "用同一把尺子复验融合", "?0.032853 ± 0.004621，仍比 E120 差 11.04%"],
          ["01-K3误差拆解", "把 7 个关键点的误差拆开看", "?K3 中位 49.4px = K1 的 1.85 倍，且系统性朝左偏"],
          ["01-RGBonly色彩增强", "只开 HSV，想治过拟合", "?0.030779，K3 反而更歪（58.6px）"]]),
        ("l", "这四页有一个共同结论：<b>把尺子换准（E120）之后，前面「补洞能提升」的说法全部不成立</b>；"
              "而 K3（食指根）始终是最差的那个点，改深度改不动它"),
    ], "green")

    p.full("本册 18 页的阅读顺序", [
        ("t", ["#", "页名", "回答什么"],
         [["1", "00-总览-第二轮怎么走", "为什么要推倒重来"],
          ["2", "01-基准线-hand_r2", "基准钉在哪，为什么换数据集"],
          ["3", "01-怎么训练-怎么推理-怎么评测", "一套流程走完是什么样"],
          ["4", "01-基准实测-三代各3seed", "8/11/26 谁更好、种子波动多大"],
          ["5", "01-切分与关键点编号", "谁进训练、谁进测试、7 个点是什么"],
          ["6", "01-七套数据集", "七套第 4 通道长什么样"],
          ["7", "01-数据集的分布与校验", "七套数据的洞率与饱和率"],
          ["8", "01-生成深度-融合与纯生成", "生成值整张用 vs 只填洞"],
          ["9", "01-深度探针-这张图其实是桌面高度图", "手背深度到底在表达什么"],
          ["10", "01-穷举纪律与判据", "怎么判「真变差」和「没测准」"],
          ["11", "01-关掉早停-波动塌了16倍", "先量噪声地板"],
          ["12", "01-E120的best与last-稳定性差别", "best 与 last 差多少"],
          ["13", "01-E120重跑C5-seed0冲到最好但标准差涨12倍", "融合在准尺子下还灵不灵"],
          ["14", "01-K3误差拆解-系统性朝左偏", "最差的点差在哪"],
          ["15", "01-RGBonly色彩增强-想治过拟合结果K3更歪", "换数据增强有没有用"],
          ["16", "01-交叉评测-掉分来自训练时", "是训坏了还是测试时读不懂"],
          ["17", "01-权重平均-直接平均会崩", "权重平均这条捷径通不通"],
          ["18", "01-候选清单与进度", "方向 1 一共试了哪些、还剩什么"]]),
    ], "blue")

    p.full("测试集固定 s5 那个人，89 帧，训练时从没见过", [
        ("l", "这一条是整轮的底线：所有成绩都在<b>没见过的人</b>身上量，不许拿同人数据充数"),
    ], "green")

    p.full("「取长补短」的正确定义 —— 我曾经理解反过一次", [
        ("l", "<b>深度相机的长处</b>：每像素有绝对毫米尺度"),
        ("l", "<b>生成网络的长处</b>：形状对、没有洞"),
        ("l", "两者合起来 = 一张<b>有绝对尺度、无洞</b>的深度图 ← 这才是目标"),
        ("l", "<b>替代</b>（用生成换掉真实）不是目标，替代成功只是融合的副产品"),
        ("l", "我已经证明过替代不行：相关系数 0.8924、逐像素标准差 90mm、有符号偏差 −0.00（误差随机，修不掉）"),
    ], "green")

    p.full("为什么「什么都不修」反而是最好的：洞是信息，不是缺陷", [
        ("t", ["原因", "说人话"],
         [["!洞本身是信息", "!洞里留 0，模型读到的是「这个像素不可信」。填上等于把不确定性伪造成确定性"],
          ["!洞的位置也是信息", "!相机在边缘、反光、超距处失效，这些位置正好是手指缝和手桌交界 —— 关键点最容易错的地方"],
          ["训练集只有 146 帧", "!中位数 / inpaint / 滤波各有自己的先验，数据少学不掉，变成系统性偏差"],
          ["深度本来信息量就低", "!第一轮 34 项矩阵：手背清零 +11.93%（有用），腹部 −5.8%、手心 −0.8%（没用）"]]),
        ("l", "所以这一轮的结论是<b>正面</b>的：洞不是缺陷，是传感器在<b>诚实报告它测不到</b>"),
        ("l", "天花板在哪：NME 0.03 ≈ 框对角线 3%，剩下的误差来自标注抖动和「点该标在哪」的定义模糊，改深度碰不到"),
    ], "green")
    return p


# ------------------------------------------------------------------ 第 2 页
def page_baseline():
    p = Page("r2p01", "01-基准线-hand_r2")
    p.title("01 基准线 · 原生 npy，一个像素都不补",
            "对应文档 docs/00-约定与基准线.md 第二节、docs/01-数据集篇 第三节")

    p.row([
        dict(title="基准是什么", color="blue", items=[
            ("l", "数据集　<b>hand_r2</b>（原生 npy，洞 12.75%）"),
            ("l", "训练　　<b>146</b> 帧（s1 75 + s3 71）"),
            ("l", "验证　　<b>30</b> 帧（s1 + s3，每 6 帧抽 1）"),
            ("l", "测试　　<b>89</b> 帧（s5，换人）"),
            ("l", "模型　　yolo26n + 8 + 11（只在这一阶段比）"),
        ]),
        dict(title="为什么不是 filtered", color="green", items=[
            ("l", "拿 filter_depth.py 处理过的数据当基准，"),
            ("l", "等于用被修饰过的起点去证明修饰有用。"),
            ("l", ""),
            ("l", "基准必须是没动过的那份；"),
            ("l", "滤波降级成候选 C1，跟别人一起排队。"),
        ]),
    ])

    p.full("为什么重造数据集：第一轮的 hand 有三个硬伤", [
        ("t", ["硬伤", "实测", "后果"],
         [["val 和 train 是同一段\n32 秒录像的相邻帧", "train 20:01:46~20:02:11\nval 20:02:11~20:02:14",
           "九个模型 mAP50(B)\n全是 0.995，早停失效"],
          ["训练集只有 52 张", "s1 里切的", "学不够，方差大"],
          ["测试集和训练同人", "hand_common 也是 s3 那个人", "不能证明泛化"]]),
    ], "red")

    p.full("hand_r2 从哪来：三个 session，按人切", [
        ("t", ["session", "标签帧", "用在哪", "深度洞比例"],
         [["session1_200146", "75", "train + val", "12.67%"],
          ["session3_200348", "101", "train + val", "12.90%"],
          ["!session5_200946", "!89", "!test（跨人）", "!13.85%"],
          ["?session2_200247", "?68", "?排除：左手，标注方案也不同", "?"],
          ["?s4 / s6~s12", "?0", "?排除：没标注，共 886 帧", "?"]]),
        ("l", "三份合计 <b>265 帧</b>，全部人工核过标签合法性、贴边、相邻帧位移"),
    ], "plain")

    p.full("为什么后面全用 26，代价是什么", [
        ("l", "<b>好处</b>：三代只比这一次，之后只跑 26，算力是三分之一，能把穷举做深（一项候选 × 3 seed ≈ 27 分钟）"),
        ("l", "<b>代价</b>：第二轮所有结论只绑在 26 上。第一轮已实测同一个深度改动三代的反应能差 40 个百分点，不许外推"),
    ], "yellow")
    return p


# ------------------------------------------------------------------ 第 2.5 页
def page_pipeline():
    p = Page("r2p01c", "01-怎么训练-怎么推理-怎么评测")
    p.title("01 一次实验的完整链路：训练 → 推理 → 匹配 → 算分",
            "对应文档 docs/01-数据集篇 二.4 与附录 B｜21 次训练全部从同一个干净起点出发")

    p.flow([
        ("1 训练　train_r2.py", [
            "起点：官方通用 4 通道权重（从没在这批手背数据上训过）",
            "数据：hand_r2*/rgbd/data_rgbd.yaml",
            "120 轮上限 / patience 20 / batch 4 / imgsz 640 / seed N",
            "产出：weights/best.pt —— fitness 最高的那一轮"]),
        ("2 推理　test_all.py → ev.run_pose_model()", [
            "一张图读一次、前向一次，不做批量、不做 TTA",
            "conf=0.05 / imgsz=640 / rect=False / augment=False"]),
        ("3 匹配　ev.find_best_prediction()", [
            "每个预测框都和 GT 框算 IoU，取 IoU 最大的那个实例",
            "IoU ≥ 0.50 才算命中；没命中就记 None，不猜"]),
        ("4 算分　ev.calculate_nme()", [
            "d_k = 预测点与 GT 点的像素距离",
            "NME_k = d_k ÷ GT 框对角线，只算 visibility > 0 的点"]),
        ("5 落盘　summary.csv", [
            "nme / matched / total / avg_ms 一行一个模型"]),
    ], color="blue", w=640)

    p.full("「模型是干净的」怎么证明：查每个实验目录的 args.yaml", [
        ("t", ["检查项", "结果", "说明"],
         [["起点权重指向谁", "!21 个全部指向官方通用 4 通道", "!没有一条指向 train_weight 里用过的手背权重"],
          ["resume（接着上次训）", "!21 个全部 false", "!每次都从起点权重重新开始"],
          ["第一层输入通道", "!21 个全部 4", "!启动前用 weight.shape[1] == 4 逐个验过"],
          ["数据划分", "21 个同一套 146 / 30 / 89", "只有第 4 通道的造法不同"],
          ["随机种子", "0 / 1 / 2 各一次", "同一配置换种子，用来量噪声地板"]]),
        ("l", "结论：<b>唯一变量就是「第 4 通道怎么造」和「随机种子」</b>，别的都锁死了"),
    ], "green")

    p.row([
        dict(title="训练超参（与原项目逐项一致）", color="blue", items=[
            ("l", "轮数上限　<b>120</b>　早停 patience <b>20</b>"),
            ("l", "batch <b>4</b>　imgsz <b>640</b>　workers 0"),
            ("l", "优化器　ultralytics 默认 auto"),
            ("l", "lr0 <b>5e-4</b>　lrf 0.01　warmup 10"),
            ("l", "amp / cache　都关"),
        ]),
        dict(title="刻意关掉的增强", color="red", items=[
            ("l", "<b>fliplr / flipud = 0</b>"),
            ("l", "关键点有左右语义，翻转会把标签翻错"),
            ("l", "<b>mosaic / mixup / copy_paste = 0</b>"),
            ("l", "拼图破坏关键点拓扑与深度通道"),
            ("l", "<b>hsv_h / hsv_s / hsv_v = 0</b>"),
            ("l", "色彩增强会把第 4 通道当颜色一起变色"),
        ]),
    ])

    p.full("推理这一步有两个坑，都在代码里", [
        ("t", ["坑", "不这么做会怎样"],
         [["4 通道图必须 IMREAD_UNCHANGED 读", "默认 IMREAD_COLOR 会把第 4 层<b>静默丢掉</b>，变成 3 通道照样能跑，只是深度没了"],
          ["conf 必须压到 0.05", "门槛设高了会「框没出来 → NME 算不了」，那不是模型准，是没让它说话"]]),
    ], "yellow")

    p.full("评分口径：为什么除以框对角线，不除以图宽", [
        ("l", "d_k　　= sqrt((预测x − 真值x)² + (预测y − 真值y)²)　　单位：像素"),
        ("l", "NME_k = d_k ÷ GT 框对角线　　单位：无（跨图可比）"),
        ("l", "NME　 = 所有 visibility > 0 的点的 NME_k 的平均"),
        ("l", "除以<b>框对角线</b>而不是图宽，是为了让「手离镜头远近」不影响分数"),
    ], "grey")
    return p


def page_base_result():
    p = Page("r2p01b", "01-基准实测-三代各3seed")
    p.title("01 基准实测 · 8 / 11 / 26 各跑 3 个 seed，26 均值最低",
            "对应文档 docs/00-约定与基准线.md 第二节｜图：docs/figures-r2/base-three.png")

    p.full("9 次训练的成绩（hand_r2 test，s5 那个人 89 帧）", [
        ("t", ["代", "seed 0", "seed 1", "seed 2", "均值", "标准差", "组内跨度"],
         [["v8", "!0.028466", "0.039051", "0.036668", "0.034728", "0.005553", "37.2%"],
          ["11", "0.036882", "0.049765", "0.028542", "0.038397", "0.010692", "74.4%"],
          ["26", "0.037932", "!0.028471", "!0.026354", "!0.030919", "0.006165", "43.9%"]]),
        ("l", "全部 <b>89/89 命中</b>，conf 0.05 / imgsz 640 / match_iou 0.50，口径与第一轮一致"),
    ], "plain")

    p.image(FIG_DIR / "base-three.png", "每个点是一个 seed，黑线是该代的均值", w=620)

    p.row([
        dict(title="能这么说", color="green", items=[
            ("l", "同一个数据集、同一套口径、各 3 个 seed，"),
            ("l", "<b>26 的均值最低</b>："),
            ("l", "比 v8 好 11.0%"),
            ("l", "比 11 好 19.5%"),
        ]),
        dict(title="不能这么说", color="red", items=[
            ("l", "seed 0 上 <b>v8 比 26 好 33.3%</b>。"),
            ("l", "而单个模型换种子的波动就是 37%~74%。"),
            ("l", "<b>模型间差距 &lt; 种子间波动</b>，"),
            ("l", "所以不能说\"26 一定比 v8 准\"。"),
        ]),
    ])

    p.full("那为什么还是用 26", [
        ("l", "不是为了精度，是为了算力：三选一之后只跑一种，"),
        ("l", "一项候选 × 3 seed 约 27 分钟，能把方向 1 的候选穷举做得更深。"),
        ("l", "<b>代价</b>：第二轮所有结论只绑在 26 上，第一轮已实测同一个深度改动三代的反应能差 40 个百分点，不许外推。"),
    ], "yellow")

    p.full("验证集这次的表现：mAP50(B) 还是饱和，但有区分度的是 mAP50-95(B)", [
        ("t", ["项", "实测"],
         [["mAP50(B)", "0.995 几乎全程（只有 26 的 seed0 第 1 轮出现过 0.9506）"],
          ["mAP50-95(B)", "v8 0.632~0.932 / 11 0.584~0.958 / 26 0.144~0.911"],
          ["fitness 最高点", "v8 s0 第 46 轮 / 11 s0 第 47 轮 / 26 s0 第 37 轮 / 26 s1 第 51 轮"],
          ["best.pt 选的是", "中段那一把，不是\"训到最后\""]]),
    ], "blue")
    return p


# ------------------------------------------------------------------ 第 3 页
def page_datasets():
    p = Page("r2p02", "01-七套数据集")
    p.title("01 七套数据集 · 只换第 4 通道，前三通道逐字节相同",
            "对应文档 docs/01-数据集篇 第三节｜图：docs/figures-r2/ch4-five.png、ch4-seven.png")

    p.full("五套分别怎么造", [
        ("t", ["代号", "目录", "第 4 通道怎么来", "洞%", "饱和255%"],
         [["!D0", "!hand_r2", "!原生 npy，洞留 0（基准）", "!12.75", "!0.44"],
          ["C1", "hand_r2_filtered", "filter_depth.py 滤波", "0.00", "4.21"],
          ["C2", "（等效 D0）", "洞里填零 = 原生 npy 原本就是 0", "12.75", "0.44"],
          ["C3", "hand_r2_median", "洞里填这一帧有效像素的中位数", "0.00", "0.44"],
          ["C4", "hand_r2_inpaint", "cv2.inpaint(Telea) 半径 3", "0.00", "4.24"],
          ["D1", "hand_r2_d1", "编码区间从 1100~1850 缩到 1200~1700", "12.75", "52.46"],
          ["C6", "hand_r2_gen", "整张都用 26 生成，深度相机一点不用", "0.00", "1.24"],
          ["!C5", "!hand_r2_fuse", "!洞外用真实、洞里用对齐后的生成（取长补短）", "!0.00", "!1.00"]]),
        ("l", "编码一律截断（不是四舍五入）：<b>ch4 = 1 + (clip(d,low,high) − low) × 254 / (high − low)</b>"),
        ("l", "基准 1 个通道值 = <b>2.95mm</b>；D1 是 <b>1.97mm</b>，代价是 52.5% 的像素被压到饱和"),
    ], "blue")

    p.image(FIG_DIR / "ch4-seven.png",
            "同一帧（color_2026_07_28_20_09_47_772952，洞 14.93%）的七套第 4 通道："
            "洋红=洞，暗红=饱和。前五套只动真实深度，后两套把生成深度用进来")
    return p


# ------------------------------------------------------------------ 第 4 页
# ------------------------------------------------------------------ 生成深度这页
def page_fusion():
    p = Page("r2p02b", "01-生成深度-融合与纯生成")
    p.title("01 补上生成深度 · 融合（C5）和纯生成（C6）",
            "对应文档 docs/01-数据集篇 三.8｜老师那条判词要的是「取长补短」，前五套全在改真实深度，一条都没碰生成")

    p.full("为什么必须补这两个候选", [
        ("l", "老师原话：<b>生成深度证明不了有效</b> —— 不是「生成深度没用」，是「没证明有用」"),
        ("l", "前五套（D0/C1/C3/C4/D1）改的全是深度相机的值，生成深度一个像素都没进来"),
        ("l", "「取长补短」= 深度相机给<b>绝对毫米尺度</b>、生成网络给<b>无洞的形状</b>，合起来才是一张能用的深度图"),
        ("l", "替代深度相机不是目标，只是融合成功的副产品 —— 这一点我曾经理解反过一次"),
    ], "grey")

    p.hboxes([
        ("深度相机的长处", ["每像素是绝对毫米", "洞以外都准"]),
        ("生成网络的长处", ["处处有值、没有洞", "形状对、边缘平滑"]),
        ("两边的毛病", ["真实：11~15% 是洞", "生成：只有相对值，没有米"]),
    ], color="blue")

    p.full("融合的五步（只有第 ④ 步是关键）", [
        ("t", ["步", "做什么"],
         [["①", "读原生 npy，d == 0 或 d == 65535 记为洞"],
          ["②", "洞以外：ch4 = 1 + (clip(d,1100,1850) − 1100) × 254 / 750　← 与 D0 逐位相同"],
          ["③", "用 yolo26n-depth.pt 算一张生成深度，1%/99% 分位归一化到 1~255"],
          ["!④", "!在洞以外的像素上最小二乘拟合 a, b，使 (a·生成 + b) ≈ 真实编码值"],
          ["⑤", "洞里：ch4 = clip(round(a·生成 + b), 1, 255)"]]),
        ("l", "第 ④ 步是全部关键：用洞外那 87% 的真实值去校准生成值的尺度。"
              "不拟合就直接填，接缝肉眼可见"),
    ], "blue")

    p.full("实测拟合系数（抽 s1 的 12 帧）", [
        ("t", ["量", "中位", "范围"],
         [["a（斜率）", "0.4745", "0.4389 ~ 0.5223"],
          ["b（截距）", "114.73", "108.25 ~ 119.84"],
          ["洞外 生成 vs 真实 相关系数", "0.5084", "0.465 ~ 0.575"]]),
        ("l", "相关只有 0.51，比第一轮手背生成深度那次的 0.8924 低很多 —— "
              "<b>口径不同</b>：这里算洞外整张（含大片平坦区），第一轮是在挑出的有效对上算的"),
    ], "grey")

    p.image(FIG_DIR / "fuse-how.png",
            "① 真实深度（灰=洞 14.93%）② 生成深度（处处有值，但没有米）"
            "③ 融合结果（洞 0%）④ 洞以外改了多少 —— 最大差 0、全黑，一个像素没动", w=780)

    p.full("两套数据集长什么样", [
        ("t", ["代号", "目录", "第 4 通道从哪来", "洞%", "饱和255%"],
         [["!D0", "!hand_r2", "!深度相机原生 npy，洞不补（基准）", "!12.75", "!0.44"],
          ["C6", "hand_r2_gen", "整张图都由 26 生成，相机一点不用（对照组）", "0.00", "1.24"],
          ["!C5", "!hand_r2_fuse", "!洞外用相机、洞里用对齐后的生成（取长补短）", "!0.00", "!1.00"]]),
        ("l", "C6 是对照组。<b>不设它，C5 变好时说不清是「补洞补得对」还是「生成值本身更合模型口味」</b>"),
        ("l", "C5 的饱和 1.00%，是 C1 滤波（4.21%）的四分之一 —— 洞里不再是假的「无限远」"),
    ], "green")

    p.full("建完做了四项校验，全过", [
        ("t", ["查什么", "怎么查", "结果"],
         [["!图数=标签数", "!rgb 146/30/89、rgbd 146/30/89 逐个数", "!全部相等"],
          ["!洞外与 D0 逐位相同", "!抽 24 张，只比非洞像素", "!0 张不一致（A/B 命门）"],
          ["拟合成功率", "每帧单独拟合，记 fit_ok", "train 146/146、val 30/30、test 89/89 全成功"],
          ["第 4 通道范围", "逐张读 min/max", "C6 每张 1~255、没有 0（生成深度不存在洞）"]]),
        ("l", "「洞外逐位相同」这一条保证 C5 与 D0 的差别<b>只有洞里那 12.75%</b>，"
              "不会因为顺手改了别的地方而说不清归因"),
    ], "green")

    p.full("踩到的坑：三路并行抢同一个 cache 文件", [
        ("l", "首跑 --stage fusion --jobs 3，c6_26_s1 在 0.1 分钟退出："),
        ("l", "<font face=\"Consolas\" color=\"#b85450\">PermissionError: [WinError 32] 另一个程序正在使用此文件，进程无法访问。"
              "hand_r2_gen\\rgbd\\labels\\train.cache</font>"),
        ("l", "原因：新数据集第一次训练要写 labels/train.cache，三个进程同时写，"
              "后到的 path.unlink() 撞上别人正在写"),
        ("l", "绕法：<b>新数据集第一次训必须串行跑一个 seed 把 cache 生出来</b>，之后才能并行"),
    ], "red")

    p.full("还没出成绩，这一页不作结论", [
        ("l", "6 次训练（C6/C5 × 3 seed）正在进行，全部要等 3 个 seed 跑完才能看均值"),
        ("l", "前面四个候选已经教育过一次：<b>融合首跑单 seed 看着像「提升 12.8%」，补到 3 seed 变成「+2.1%」</b>"),
        ("l", "所以这一页只写做法、校验和坑，成绩等跑完填，一个 seed 的数字一律不许写进文档"),
    ], "yellow")
    return p

def page_probe():
    p = Page("r2p02c", "01-深度探针-这张图其实是桌面高度图")
    p.title("01 六个候选全输之后，把深度值读出来看",
            "对应文档 docs/01-数据集篇 三.9｜改了八轮第 4 通道都赢不了，先回答一个笨问题：这张图里到底有没有手")

    p.hboxes([
        ("框内（手）  占 43.3%", ["中位 1593 mm", "P5~P95 = 1357~1809", "跨度 452 mm"]),
        ("框外（桌面）占 56.7%", ["中位 1779 mm", "P5~P95 = 1138~1829", "跨度 691 mm"]),
        ("关键点之间", ["同帧 7 点高度差", "中位 419 mm", "← 真正有信息的是这个"]),
    ], color="blue")

    p.full("手和桌子的差别，淹没在桌面自己的起伏里", [
        ("t", ["比什么", "差值", "说明"],
         [["!手 vs 桌子", "!186 mm", "!框内中位 1593 vs 框外中位 1779 —— 手只是近了一点点"],
          ["桌面自己起伏", "691 mm", "框外 P5 1138 到 P95 1829，是「手 vs 桌子」的 3.7 倍"],
          ["!同帧点间高度差", "!419 mm", "!7 个关键点最大减最小，是「手 vs 桌子」的 2.3 倍"]]),
        ("l", "这张深度图本质上是一张<b>桌面高度图</b>，手只是凸起来 186mm 的一小块。"),
        ("l", "模型真正能抓的是<b>形状</b>（点间的 419mm），不是绝对距离 —— 所以拿绝对毫米做文章全都白忙。"),
    ], "green")

    p.full("一眼看懂：六个候选为什么全输", [
        ("t", ["做法", "对深度图干了什么", "结果"],
         [["!D0 原生", "!洞里留 0 = 明说「这里测不到」", "!基准，最好"],
          ["C1/C3/C4/C5", "把洞填上 = 把「测不到」伪装成「测到了」", "手和桌子只差 186mm，填的值淹在噪声里"],
          ["D1 缩窄区间", "把同一份噪声放大 1.5 倍", "不会变干净"],
          ["C6 纯生成", "丢掉绝对尺度", "连 186mm 的相对关系都保不住"]]),
        ("l", "补洞抹掉了「这里不可信」这个信息，却没换来任何精度 —— 这是六连败的机制。"),
    ], "yellow")

    p.full("这一页的边界", [
        ("l", "探针只统计 test 前 60 帧、只按 GT 框粗分内外，没有逐像素抠手，也没在 train/val 上做"),
        ("l", "数字用来<b>解释机制</b>，不用来当成绩；八个候选的成绩仍以三 seed 均值为准"),
        ("l", "2026-12-07 18:43 重跑一次，数字与首次完全一致"),
    ], "grey")

    p.full("两个训练探针：拿掉深度 / 多加数据，都没赢（19:37 跑完）", [
        ("t", ["条件", "seed0", "seed1", "seed2", "均值", "跨度", "vs D0"],
         [["!D0 基准", "0.037932", "0.028471", "0.026354", "!0.030919", "43.9%", "—"],
          ["R3 拿掉深度", "0.030313", "0.042838", "0.027298", "0.033483", "56.9%", "+8.29%"],
          ["P176 加数据", "0.034467", "0.028109", "0.034725", "0.032434", "23.5%", "+4.90%"]]),
        ("l", "<b>R3 没赢</b>：拿掉深度均值反而差 8.29%，跨度从 43.9% 涨到 56.9%，同 seed 一次大赢 20%、一次大输 50%。"
              "深度信息很弱但能让模型稳一点 —— 不能说「深度没用」。"),
        ("l", "<b>P176 没赢</b>：训练 146→176 张（+20.5%），均值差 4.90%。方差变小是扰动少，不是提升 —— 数据也不是瓶颈。"),
        ("l", "方向 1（改数据）和方向 2（改结构）各一次探针，都没跑赢基准。继续穷举，跑到赢为止。"),
    ], "yellow")
    return p


def page_e120():
    p = Page("r2p02d", "01-关掉早停-波动塌了16倍")
    p.title("01 关掉早停、跑满 120 轮：波动从 43.9% 塌到 2.55%",
            "对应文档 docs/01-数据集篇 三.11｜第一个组均值低于基准的条件，但真正的收获是方差，不是均值")

    p.hboxes([
        ("早停为什么坏", ["mAP50(B) 第 2 轮就饱和 0.995", "fitness 与真实 NME 相关性 r = −0.20", "≈ 按无关信号挑模型"]),
        ("直接后果", ["三个 seed 停在不同轮 57/71/78", "NME 波动 43.9%", "best.pt 就是最后一轮"]),
        ("只改一项", ["patience 20 → 120", "其余全同 D0 基准", "统一跑满 120 轮"]),
    ], color="blue")

    p.full("三个 seed 的结果（全部 89/89 命中）", [
        ("t", ["条件", "seed 0", "seed 1", "seed 2", "均值", "标准差", "跨度"],
         [["D0 基准（早停）", "0.037932", "0.028471", "0.026354", "0.030919", "0.006165", "43.93%"],
          ["!E120（跑满 120）", "!0.029975", "!0.029556", "!0.029228", "!0.029586", "!0.000374", "!2.55%"]]),
        ("l", "同 seed 配对：seed0 <b>−20.98%</b>、seed1 +3.81%、seed2 +10.91% —— <b>方向不一致</b>，"
              "按纪律不许写「变准了」，4.31% 的均值优势落在噪声内。"),
    ], "green")

    p.full("真正能写进论文的，是方差这一条", [
        ("l", "标准差 <b>0.006165 → 0.000374（小 16 倍）</b>，三个 seed 落在 0.0292~0.0300 这条窄缝里。"),
        ("l", "D0 最差 0.037932，E120 最差 0.029975 —— <b>最坏情况好了 20.98%</b>："
              "不是「有时更好」，而是「再也不会像 seed0 那样烂」。"),
        ("l", "结论：那 43.9% 的波动主要来自<b>早停在哪一轮停</b>，不是模型学得好不好。"
              "后续所有实验都用「跑满 120 轮」这个设置。"),
    ], "green")

    p.full("这一页的边界", [
        ("l", "只测了 26 一代、同一套 hand_r2 划分、3 个 seed；8/11 没跑这个设置"),
        ("l", "E120 的 4.31% 均值优势不写进结论；可复现的是方差收益（16 倍）"),
        ("l", "台账 runs/r2_eval/runs_probe.csv；权重 yolov8_rgbd_detection/runs/pose/runs/train_r2/e120_26_s*/"),
    ], "grey")
    return p



def page_soup():
    p = Page("r2p02e", "01-权重平均-直接平均会崩")
    p.title("01 把三个 seed 平均成一个模型：NME 从 0.029586 崩到 0.189285",
            "对应文档 docs/01-数据集篇 三.12｜便宜的尝试，明确的负结果")

    p.hboxes([
        ("前提看着很好", ["E120 三个 seed 都稳：0.029975 / 0.029556 / 0.029228", "标准差只有 0.000374", "三个水平很接近"]),
        ("做法", ["soup_e120.py：879 张量逐项平均", "浮点转 float32 累加再除 3", "整数计数张量取第一个"]),
        ("结果", ["NME 0.189285，差 6.4 倍", "89/89 仍命中，但点全歪", "K1 误差 290px"]),
    ], color="blue")

    p.full("为什么失败：混乱全在检测头 model.23.*", [
        ("t", ["张量", "三个 seed 最大相对差异", "平均后幅值 / 单 seed"],
         [["model.23.one2one_cv4_sigma.1.bias", "0.8687", "!0.401"],
          ["model.23.cv4_kpts.0.bias", "0.8638", "!0.517"],
          ["model.23.cv4.2.1.bn.running_mean", "0.7915", "0.716"]]),
        ("l", "head 的 bias 符号在三个 seed 之间近乎随机："
              "同一通道 seed0 是 +0.15、seed1 是 +0.043、seed2 是 −0.143。"
              "直接相加互相抵消，把判别幅值砍到 40%~72%。"),
    ], "red")

    p.full("能写进论文的（负结果也要写）", [
        ("l", "model soup 在这个任务上不成立：检测头通道跨 seed 不对齐，不能平均。"),
        ("l", "这条堵住答辩问题「为什么不用多模型平均提升稳定性」——试过了，崩了 6.4 倍。"),
        ("l", "排除脚本错误：879 张量形状全对、抽查平均值落在三者之间、checkpoint 能正常加载、89/89 命中。"),
    ], "green")

    p.full("边界与复现", [
        ("l", "只平均了 E120 的 3 个 seed；没试对齐通道后再平均（那是另一个课题，本轮不做）。"),
        ("l", "复现：python soup_e120.py → python test_all.py --dataset-root hand_r2 --weights train_weight/yolo26n_e120_soup.pt"),
        ("l", "输出 runs/r2_eval/e120_soup/summary.csv；权重 train_weight/yolo26n_e120_soup.pt"),
    ], "grey")
    return p


def page_e120_last():
    p = Page("r2p09", "01-E120的best与last-稳定性差别")
    p.title("01 E120 的 best.pt 和 last.pt：都没赢，但 best 的稳定性好 4.5 倍",
            "对应文档 docs/01-数据集篇 三.13｜同一批训练的两种取权重方式，全部 89/89 命中")
    p.full("两种权重都能用，区别在方差", [
        ("t", ["口径", "seed 0", "seed 1", "seed 2", "均值", "标准差", "命中"],
         [["E120 best.pt", "0.029975", "0.029556", "0.029228", "!0.029586", "!0.000374", "89/89 ×3"],
          ["E120 last.pt", "0.029843", "0.026942", "0.029857", "0.028881", "0.001679", "89/89 ×3"]]),
        ("l", "best 的标准差 0.000374 vs last 0.001679 —— best 小 <b>4.5 倍</b>。"),
        ("l", "两者本来就是同一批跑满 120 轮的训练，不存在「last 更好」的结论；后续统一用 best.pt。"),
    ], "green")
    p.full("台账", [
        ("l", "runs/r2_eval/e120_26_s{0,1,2}/summary.csv 与 runs/r2_eval/e120_last_26_s{0,1,2}/summary.csv"),
        ("l", "口径：conf 0.05 / imgsz 640 / IoU≥0.50 / test 89 帧跨人"),
    ], "grey")
    return p


def page_e120_c5():
    p = Page("r2p10", "01-E120重跑C5-seed0冲到最好但标准差涨12倍")
    p.title("01 在 E120 新尺子下重跑 C5 融合：seed0 冲到 0.025742，但标准差涨了 12 倍",
            "对应文档 docs/01-数据集篇 三.14｜生成深度在洞区有用，但直接覆盖会毁掉「测不到」这个信号")
    p.hboxes([
        ("C5 是什么", ["洞外用真实毫秒值", "洞里填对齐后的生成深度", "只动 12.75% 的像素"]),
        ("看到的", ["seed0 last 冲到 0.025742", "全场最好单次", "比 E120 基准 best 好 13%"]),
        ("但", ["三 seed 标准差涨 12 倍", "seed2 仍是 0.037261", "seed0 与 seed2 差 33%"]),
    ], color="yellow")
    p.full("三口径对照", [
        ("t", ["口径", "seed0", "seed1", "seed2", "均值", "标准差", "K3均px"],
         [["C5 早停 best", "0.029092", "0.030193", "0.037261", "0.032182", "0.004433", "60.718"],
          ["E120_C5 best", "0.028044", "0.033254", "0.037261", "0.032853", "0.004621", "63.135"],
          ["!E120_C5 last", "!0.025742", "0.031806", "0.037456", "!0.031668", "0.005859", "58.412"]]),
        ("l", "单 seed 的好成绩不作数。只能写：生成深度在洞区有用（seed0 证明可能性），"
              "直接覆盖洞区会毁掉「这里测不到」这个不可信信号，导致不同 seed 撕裂。"),
    ], "green")
    p.full("台账", [
        ("l", "runs/r2_eval/e120_c5_26_s{0,1,2}/summary.csv 与 runs/r2_eval/e120_c5_last_26_s{0,1,2}/summary.csv"),
    ], "grey")
    return p


def page_k3():
    p = Page("r2p11", "01-K3误差拆解-系统性朝左偏")
    p.title("01 K0~K6 逐点误差：K3 拖后腿，一半是系统性朝左偏 50px",
            "对应文档 docs/01-数据集篇 三.15｜89 帧 × 3 seed = 267 样本，数字落盘在 runs/r2_eval/k3_diagnostic/")
    p.full("逐点拆解（按平均误差降序）", [
        ("t", ["点", "平均误差px", "mean(dx)", "mean(dy)", "std(dx)", "周围15×15洞率"],
         [["?K3 手臂侧", "?51.473", "?−50.421", "−2.892", "15.829", "?5.149%"],
          ["K1 食指指尖", "27.864", "+23.179", "+4.450", "9.684", "1.498%"],
          ["K5", "27.481", "−26.780", "−3.300", "7.161", "0.000%"],
          ["K4", "25.508", "−24.224", "+2.855", "6.075", "0.000%"],
          ["K0 虎口", "18.564", "−9.963", "+11.189", "9.472", "0.190%"],
          ["K2 食指根", "14.827", "+10.394", "−8.042", "6.146", "0.000%"],
          ["K6", "11.974", "−6.536", "−6.742", "8.462", "0.509%"]]),
    ], "red")
    p.full("两条结论", [
        ("l", "K3 平均误差是第 2 名 K1 的 <b>1.85 倍</b>，明显拖后腿。"),
        ("l", "K3 的 |mean(dx)|=50.4px 是 std(dx)=15.8px 的 <b>3.2 倍</b> → "
              "是「每次都往左偏 50 像素」，不是「乱猜」（系统性 vs 随机）。"),
        ("l", "K3 周围洞率 5.149%，是 K0 的 27 倍。手臂侧落在深度测不到的边缘，"
              "位置和偏移对得上 —— <b>只是相关，不是因果</b>。"),
    ], "green")
    p.full("台账", [
        ("l", "runs/r2_eval/k3_diagnostic/keypoint_summary.csv 与 per_keypoint.csv"),
        ("l", "dx = 预测x − 真值x，负号 = 预测在真值左边；conf 0.05 / imgsz 640 / IoU≥0.50"),
    ], "grey")
    return p


def page_rgbhsv():
    p = Page("r2p12", "01-RGBonly色彩增强-想治过拟合结果K3更歪")
    p.title("01 RGB-only HSV 色彩增强：想治跨人过拟合，结果 K3 恶化到 58.6px（已淘汰）",
            "对应文档 docs/01-数据集篇 三.16｜只增强前 3 通道、深度逐位不动")
    p.hboxes([
        ("动机", ["hsv 全为 0 保第 4 通道", "2 人训 3 人测易过拟合肤色", "试温和 HSV"]),
        ("实现", ["monkey-patch RandomHSV.apply_image", "存深度→增强RGB→逐位写回", "自检：深度逐位不变，RGB 差 17"]),
        ("结果", ["NME 0.029586→0.030779", "K3 51.47→58.61px", "三个 seed 同向变差 → 淘汰"]),
    ], color="blue")
    p.full("三口径对照", [
        ("t", ["口径", "seed0", "seed1", "seed2", "均值", "标准差", "K3均px"],
         [["?E120_RGBHSV best", "0.032553", "0.031144", "0.028640", "?0.030779", "0.001982", "?58.605"],
          ["E120_RGBHSV last", "0.032413", "0.030366", "0.030576", "0.031119", "0.001126", "61.007"],
          ["!E120 基准 best", "0.029975", "0.029556", "0.029228", "!0.029586", "!0.000374", "!51.473"]]),
        ("l", "色彩增强没治好跨人过拟合，反而干扰了本来就弱的深度信号。按纪律记为已淘汰。"),
    ], "green")
    p.full("台账", [
        ("l", "runs/r2_eval/e120_rgbhsv_26_s{0,1,2}/summary.csv 与 runs/r2_eval/e120_rgbhsv_last_26_s{0,1,2}/summary.csv"),
        ("l", "新脚本 train_rgb_hsv.py（保留）；自检 np.array_equal(aug[...,3], orig[...,3]) == True"),
    ], "grey")
    return p


def page_datasets2():
    p = Page("r2p03", "01-数据集的分布与校验")
    p.title("01 分布与校验 · 洞和饱和在直方图上一眼可见",
            "图：docs/figures-r2/ch4-hist.png")

    p.image(FIG_DIR / "ch4-hist.png",
            "五套第 4 通道的取值分布（对数纵轴）：D0 在 0 处一根巨柱=洞；C1/C4 在 255 处有柱=饱和；D1 255 处最高；C3 最干净")

    p.full("建完做了四项校验，全过", [
        ("t", ["查什么", "怎么查", "结果"],
         [["!图数=标签数", "!146/30/89 三份逐个数", "!全部相等"],
          ["!前三通道没被动过", "!抽 45 张与原 jpg 逐字节比", "!0 张不一致"],
          ["!第 4 通道可复现", "!抽 45 张从源 npy 重算", "!0 张不一致，最大差 0"],
          ["关键点编号三份一致", "Procrustes 穷举 7! 种置换", "s3 需 K0↔K1、K3↔K4，s1/s5 原序"]]),
    ], "green")
    return p


# ------------------------------------------------------------------ 第 5 页
def page_split():
    p = Page("r2p04", "01-切分与关键点编号")
    p.title("01 切分与编号 · 编号错了整个数据集就废了",
            "对应文档 docs/01-数据集篇 第三节｜图：docs/figures-r2/split-samples.png")

    p.image(FIG_DIR / "split-samples.png",
            "三个 split 各取一帧叠上 GT 框与 7 个关键点：K0 虎口 / K1 食指指尖 / K2 食指根 / K3 手臂侧 / K4 无名指根 / K5 小指根 / K6 靠小指根")

    p.full("为什么必须做置换：三个 session 的编号顺序不一样", [
        ("t", ["关系", "原顺序误差", "最优误差", "置换"],
         [["s1 → s3", "1.0660", "!0.3869", "![1, 0, 2, 4, 3, 5, 6]"],
          ["!s1 → s5", "!0.1708", "!0.1708", "![0,1,2,3,4,5,6] 原序"],
          ["s3 → s5", "1.0045", "0.2799", "[1, 0, 2, 4, 3, 5, 6]"]]),
        ("l", "误差 = 以质心为原点、按框宽归一化后的逐点距离，穷举 7! = 5040 种排列取最小"),
        ("l", "组内帧间抖动地板：s1 0.0042 / s3 0.0100 —— 置换带来的 2~3 倍改善远超抖动，是真实编号差异"),
        ("l", "<b>s5 和 s1 完全同序，所以用户随便标也能用；s3 必须换 K0↔K1、K3↔K4。</b>"),
    ], "yellow")

    p.full("s2 为什么整段扔掉", [
        ("l", "① 手性是反的：用 K0/K2/K4 三点叉积判方向，s1 全负 75/75、s3 全负 101/101、<b>s2 全正 68/68</b>"),
        ("l", "② 置换必须允许镜像才收敛：只允许旋转时 0.2029，允许镜像才到 0.0876 —— 任何不改手性的置换都做不到"),
        ("l", "③ 标注方案本身就不同：s2 把 K0、K1 都标在食指根部，K5 标在小指指尖，K2 标在手腕"),
        ("l", "用户也确认了：<b>s2 是左手</b>。三条独立证据指向同一结论"),
    ], "red")
    return p


# ------------------------------------------------------------------ 第 6 页
def page_discipline():
    p = Page("r2p05", "01-穷举纪律与判据")
    p.title("01 穷举纪律 · 没有这四条，穷举出来的数字全是噪声",
            "对应文档 docs/00-约定与基准线.md 第三节")

    p.full("四条纪律", [
        ("l", "<b>① 先量噪声地板，&lt;10% 当噪声</b>　同数据集只换 seed，26 成绩在 0.0516 ~ 0.0623 之间跳（跨度 20%）"),
        ("l", "<b>② 单 seed 不许下结论</b>　反例：融合首跑 0.051640（当时写「提升 12.8%」）→ 3 seed 0.058164（真实 +2.1%，反而略差）"),
        ("l", "<b>③ 一次只动一个变量</b>　反例：第一版融合同时改「洞外用哪份值」和「洞里怎么填」，跑出 0.066029 分不清归因"),
        ("l", "<b>④ 每个数字必须指回 CSV</b>　汇报成绩时同时给 runs/r2_eval/&lt;实验名&gt;/summary.csv"),
    ], "red")

    p.full("通过线（事先定好，不许事后改）", [
        ("t", ["项", "通过线"],
         [["命中数", "89/89，掉一张就没有可比性"],
          ["!3 seed 均值", "!比基准低 ≥ 10% 才算变好"],
          ["标准差", "不超过基准的 2 倍，超了就是「均值略好、方差变大」，不可用"],
          ["可复现", "能给出 runs/r2_eval/ 下的 CSV 路径"],
          ["数字一致", "verify_doc_numbers.py 查得到或算术复核得对"]]),
    ], "green")

    p.full("第一轮哪些结论还能引用，哪些不能", [
        ("t", ["能不能", "说法", "为什么"],
         [["!能", "!洞区饱和和定位精度是两件事", "!五种补洞：饱和 36.9%→3.9%，NME 反而 +2.1%"],
          ["!能", "!4 通道的收益与深度内容基本无关", "!手心第 4 层全零重训：0.159→0.132→0.135"],
          ["!能", "!同一深度改动三代反应能差 40 个百分点", "!所以 26 的结论不许外推到 8 / 11"],
          ["?不能", "?融合提升 12.8%", "?seed 0 一次，3 seed 后 +2.1%"],
          ["?不能", "?全图混合提升 17.5%", "?blend seed 1 一次，三 seed 均值 +6.8% 且方差 6 倍"],
          ["?不能", "?把 filtered 的 0.059238 当第二轮基准", "?数据集换了，划分换了，数字没有可比性"]]),
    ], "plain")
    return p


# ------------------------------------------------------------------ 第 7 页
def page_cross():
    p = Page("r2p07", "01-交叉评测-掉分来自训练时")
    p.title("01 交叉评测：换编码只动 9%，换模型差 79%",
            "对应文档 docs/01-数据集篇 三.7｜147 次评测（7 套测试集 × 21 个模型），全部 89/89 命中")

    p.hboxes([
        ("7 套测试集", ["D0 / C1 / C3 / C4 / D1 / C6 / C5", "只有第 4 通道不同"]),
        ("21 个模型", ["7 套 × 3 个种子", "全是 26"]),
        ("147 次评测", ["21 × 7", "147 次里 0 次失败"]),
    ], color="blue")

    p.full("这一步要拆开的两件事", [
        ("t", ["", "是什么", "如果它占主要，说明什么"],
         [["A", "拿改过的深度去训，训出来的模型本身更差", "「补洞」这件事本身有害，写进论文"],
          ["B", "测试那一刻把深度改了，模型看不懂", "模型对编码敏感，换个摄像头就不行"]]),
    ], "grey")

    p.image(FIG_DIR / "cross-eval.png",
            "左：按模型分组（簇内挤成线）；右：按测试集分组（簇内拉得很开）", w=760)

    p.full("同一批数字，两种读法差 8.4 倍", [
        ("t", ["", "分组方式", "极差（平均）", "最大"],
         [["横着", "同一个模型换 7 套测试集", "!9.41%", "18.73%"],
          ["竖着", "同一套测试集换 21 个模型", "?79.44%", "90.81%"]]),
        ("l", "结论：<b>掉分是训练时就被带偏的，不是测试时看不懂</b>"),
        ("l", "最差/最好 1.69~1.91 倍，横竖差 <b>8.4 倍</b>"),
        ("l", "C5/C6 也遵守这条：c6_26_s0 换测试集最多动 4.8%，但和 base_26_s0 差 27%"),
    ], "red")

    p.full("21 个模型里有 6 个「在自己家测试集上反而更差」", [
        ("t", ["模型", "自己家", "自己家 − 别人家均值"],
         [["c1_26_s2", "C1", "?+0.18%"],
          ["c5_26_s1", "C5", "?+0.65%"],
          ["c5_26_s2", "C5", "?+0.74%"],
          ["d1_26_s2", "D1", "?+1.44%"],
          ["d1_26_s0", "D1", "?+3.29%"],
          ["c6_26_s1", "C6", "?+6.89%"],
          ["（其余 15 个）", "—", "−0.43% ~ −8.35%"]]),
        ("l", "模型没背下某种编码，而是被某种编码<b>训坏了</b>。对编码的「熟悉」根本不值钱"),
    ], "yellow")

    p.full("三个种子都呈现同一条规律", [
        ("t", ["种子", "行内极差（换测试集）", "列内极差（换模型）"],
         [["seed 0", "8.33%", "?63.17%"],
          ["seed 1", "7.71%", "?22.33%"],
          ["seed 2", "12.19%", "?70.91%"]]),
        ("l", "三个种子全是「列内远大于行内」，规律不随种子变，是稳的"),
    ], "green")

    p.full("这一页的边界", [
        ("l", "只覆盖「同一代 26 + 这 7 套编码」；uint16、5 通道没试过，不许外推"),
        ("l", "换到腹部 / 手心不成立 —— 第一轮实测同一处深度改动在三代上能差 40 个百分点"),
    ], "grey")
    return p

def page_candidates():
    p = Page("r2p06", "01-候选清单与进度")
    p.title("01 方向 1 · 候选清单与进度",
            "对应文档 docs/01-数据集篇 第四、五节｜七个条件全跑完，六个候选没一个赢过「什么都不修」；"
            "后来换上 E120 这把准尺子复验，结论不变")

    p.full("方向 1 的候选清单：6 个跑完了，4 个还没碰", [
        ("t", ["编号", "怎么造第 4 通道", "数据层结果", "成绩（3 seed 均值）", "状态"],
         [["D0", "原生 npy，洞不补", "洞 12.75%", "!0.030919 ± 0.006165（基准）", "!✅ 基准"],
          ["C5", "融合：洞外真实 + 洞里对齐后生成", "洞 0%、饱和 1.0%", "!0.032182　+4.08%", "!✅ 六个候选里最好"],
          ["D1", "缩窄编码 1200~1700", "精度 1.97mm、饱和 52%", "?0.035902　+16.12%", "?✅ 方差最小"],
          ["C3", "洞里填这帧有效像素中位数", "洞 0%、饱和 0.44%", "?0.036513　+18.09%", "?✅ 三个 seed 全变差"],
          ["C4", "cv2.inpaint(Telea) 填洞", "洞 0%、饱和 4.2%", "?0.039149　+26.62%", "?✅ 跑完"],
          ["C1", "滤波 filter_depth.py", "洞 0%、饱和 4.2%", "?0.040188　+29.98%", "?✅ 跑完"],
          ["C6", "纯生成：整张都用 26 生成的", "洞 0%、饱和 1.2%", "?0.040894　+32.26%", "?✅ 全场最差"],
          ["C2", "洞里填零", "与 D0 完全等价", "—", "只留名"],
          ["D2", "uint16 编码，254 级 → 65534 级", "未做", "未做", "未做"],
          ["D3", "5 通道（RGB + 真实 + 生成）", "要改第一层，不算改结构", "未做", "未做"],
          ["D4", "深度专用数据增强", "未做", "未做", "未做"],
          ["D5", "训练集扩充（s4/s6~s12 共 886 帧无标签）", "未做", "未做", "未做"]]),
        ("l", "绿色 = 基准和六个候选里最好的那个；红色 = 跑完了但比基准差。加号后面是「比基准差多少」"),
    ], "yellow")

    p.full("六个候选全输给「什么都不修」", [
        ("t", ["条件", "seed 0", "seed 1", "seed 2", "均值", "标准差", "相对基准"],
         [["D0 原生 npy", "0.037932", "0.028471", "0.026354", "!0.030919", "0.006165", "—"],
          ["C5 融合", "0.029092", "0.030193", "0.037261", "!0.032182", "0.004433", "+4.08%"],
          ["D1 缩窄区间", "0.035411", "0.034082", "0.038214", "0.035902", "!0.002109", "+16.12%"],
          ["C3 填中位数", "0.045035", "0.033028", "0.031476", "0.036513", "0.007421", "+18.09%"],
          ["C4 cv2.inpaint", "0.044338", "0.030692", "0.042418", "0.039149", "0.007387", "+26.62%"],
          ["C1 滤波", "0.042615", "0.033634", "0.044315", "0.040188", "0.005739", "+29.98%"],
          ["C6 纯生成", "0.045981", "0.037416", "0.039287", "0.040894", "0.004503", "+32.26%"]]),
        ("l", "全部 <b>89/89 命中</b>，没有一组是靠「框没找到」才让 NME 好看的"),
    ], "red")

    p.full("换上准尺子（E120：关掉早停，patience 120）复验，结论不变", [
        ("t", ["组", "best 3-seed 均值 ± 标准差", "相对 E120", "last 均值"],
         [["!E120（4 通道基线，关掉早停）", "!0.029586 ± 0.000374", "—", "!0.028881"],
          ["E120 重跑 C5（融合）", "?0.032853 ± 0.004621", "?差 11.04%", "?0.031668"],
          ["E120 + RGB-only HSV", "?0.030779 ± 0.001982", "?差 4.03%，K3 反而更歪", "?0.031119"]]),
        ("l", "标准差也在说同一件事：E120 是 0.000374、C5 是 0.004621，<b>C5 的波动是 E120 的 12.4 倍</b>"
              " —— 融合既没赢均值，也没换来稳定"),
        ("l", "所以「C5 是六个候选里最好」这句仍然成立，但<b>不许升级成「融合有效」</b>；"
              "换成准尺子之后，「补洞能提升」这个说法整个不成立了"),
    ], "yellow")

    p.image(FIG_DIR / "candidates.png",
            "红虚线是 +10% 通过线，黑实线是每个候选的配对均值。"
            "C5 的 seed0 是 −23.3%，所以纵轴必须往下放开", w=660)

    p.full("这一轮唯一一个正面结果：生成深度用对了地方", [
        ("l", "同样是生成深度，<b>整张用是全场最差</b>（C6 +32.26%），<b>只在洞里用是六个候选里最好</b>（C5 +4.08%）"),
        ("l", "两者差 <b>27.07%</b>。C6 三个 seed 全部变差、方向一致，不是噪声"),
        ("l", "读法：生成深度的信息不是没用，是在洞外那些<b>真实值明明准确的区域上反而成了负担</b>"),
        ("l", "但 C5 均值仍比基准差 4.08%，同 seed 配对三个方向也不一致（−23.30% / +6.05% / +41.38%）"),
        ("l", "<b>所以 C5 不许写成「有效」</b>，只能说「六个候选里最好」。要判它真有没有用，seed 得加到 5 个以上，本轮没做"),
    ], "green")

    p.full("洞补得越干净，定位反而越差", [
        ("l", "C3 填中位数是<b>数据层最干净</b>的一档：洞 0%、饱和只占 0.44%（滤波 4.21%、inpaint 4.24%）"),
        ("l", "它也是<b>唯一一个三个 seed 全部变差、幅度几乎一样</b>的候选：+18.73% / +16.01% / +19.44%"),
        ("l", "推测（标注为推测）：洞里填 0 时模型能稳定读出「这片不可信」；填个中位数就变成了"
              "<b>看起来可信、其实是编的</b>值。噪声不可怕，伪装成信号的噪声才可怕"),
    ], "green")

    p.full("每一项分别在赌什么、赌赢了没有", [
        ("t", ["编号", "赌的是什么", "结果", "读法"],
         [["C1", "滤波的平滑本身有用", "?+29.98%", "第一轮它在旧划分上最好，那是被修过的基准"],
          ["C3", "洞里有值总比没值好", "?+18.09%", "中位数是常数，洞区内部没有形状"],
          ["C4", "洞里该有形状，交给图像修补猜", "?+26.62%", "inpaint 猜的是纹理不是距离"],
          ["D1", "精度被 uint8 量化卡住", "?+16.12%", "方差降到 12.1%（全表最低），但均值更差"],
          ["C6", "生成深度整体比深度相机好", "?+32.26%", "整张换掉 = 把真实毫米尺度也扔了"],
          ["C5", "两边各取长处就能赢", "!+4.08%", "!方向对了（赢 C6 27.07%），但没赢过不修"]]),
    ], "yellow")

    p.full("贯穿全程的一条边界", [
        ("l", "这一整套只在<b>手背 + 26</b>上成立。腹部、手心第一轮做完了，不再碰"),
        ("l", "第一轮实测同一处深度改动在三代上反应能差 40 个百分点，所以不许写成「补洞对所有模型都没用」"),
        ("l", "D2~D5 四项<b>没做</b>，不是「没效果」"),
    ], "grey")
    return p


# ------------------------------------------------------------------ 方向二 第 1 页
def page_model_overview():
    p = Page("m2p00", "00-总览-方向二怎么走")
    p.title("00 方向二总览 · 改模型结构，这是老师点名要的那一条",
            "对应文档 docs/02-模型缝合篇.md｜方向 2 已跑完四组共 21 次训练（S5/S6/S7/S8），"
            "S8 是唯一三 seed 同向的一次，但机制还没坐实")

    p.full("老师的第一条判词就是这一条", [
        ("t", ["判词", "翻成人话", "对这一页意味着什么"],
         [["模型是原生的，没有创新点", "光换输入（3 通道换 4 通道）不算创新", "必须动 YOLO 本身：加模块、改连接、换 head"]]),
        ("l", "方向 1 已经证明「只改输入数据」走不通 —— 六个候选没有一个赢过什么都不修"),
        ("l", "这恰好成了方向 2 的<b>合法性依据</b>：数据这条路已经穷举完了，必须动结构"),
    ], "blue")

    p.hflow([
        ("第一轮撞的墙", ["删层全崩", "只有第 1 层 ×0.5 有效"]),
        ("S5 / S6", ["+181 参数", "≈ 零收益"]),
        ("S7", ["+78,305 参数", "配对方向不一致"]),
        ("S8", ["+6,944 参数", "三 seed 同向 −11.2%"]),
        ("消融归因", ["id / nogen 两组", "收益来自生成深度先验"]),
    ], color=["red", "yellow", "yellow", "green", "green"])

    p.full("方向 2 全项目总表（best 口径、各 3 seed、全部 89/89 命中）", [
        ("t", ["组", "改了哪里", "参数量（增量）", "GFLOPs", "best 均值 ± std", "相对 E120"],
         [["D0", "原生 npy，早停 20 轮（旧尺子）", "2,914,908（—）", "7.08", "0.030919 ± 0.006165", "尺子不同"],
          ["!E120", "!4 通道 + 关掉早停（准尺子）", "!2,914,908（—）", "!7.08", "!0.029586 ± 0.000374", "!—"],
          ["E120_C5", "只换数据：洞外真实 + 洞里生成", "2,914,908（—）", "7.08", "?0.032853 ± 0.004621", "?+11.0%"],
          ["S5", "4 个输入通道各乘可学习系数（对照）", "2,914,912（+4）", "7.08", "?0.035615 ± 0.004893", "?+20.4%"],
          ["S6", "第 0 层输出 + 零门控深度支路", "2,915,085（+177）", "7.11", "?0.035384 ± 0.001945", "?+19.6%"],
          ["S7", "层 11/16/19 注入 + 门控融合", "2,993,213（+78,305）", "7.91", "0.029933 ± 0.005300", "+1.2%"],
          ["!S8-full", "!第 0 层提先验 + 层 16/19 DH-CA", "!2,921,852（+6,944）", "!7.09", "!0.026263 ± 0.003116", "!−11.2%"],
          ["S8-id", "同上但 scale ≡ 1（等价对照）", "2,921,852（+6,944）", "7.08", "0.027925 ± 0.004762", "−5.6%"],
          ["S8-nogen", "同上但先验里去掉生成深度", "2,921,852（+6,944）", "7.09", "?0.033315 ± 0.003460", "?+12.6%"]]),
        ("l", "GFLOPs 是第 6 轮统一重测的（7 关键点训练态模型、1×C×640×640、FlopCounterMode、基准 2,914,908）；"
              "旧文档里 17 点起点的 10.29 / 10.5 不要拿来比"),
        ("l", "S5 是数学等价的对照组，它「更差 20.4%」说明<b>这个量级的差异基本上是重训噪声</b>；"
              "S8-id 把这条噪声地板量成了 5.6%"),
    ], "blue")

    p.full("这一条能写成什么", [
        ("l", "方向 1 的结论是「<b>深度内容</b>帮不上忙」，方向 2 要回答的是「<b>深度怎么进网络</b>才帮得上忙」"),
        ("l", "这两句话合起来是一篇完整的故事：先证伪外部改法，再从结构上找真正的位置"),
        ("l", "判据不变：同一基准、3 个种子、每个数字能指回 CSV、<b>必须同时报参数量与 GFLOPs</b>"),
        ("l", "S8 是目前唯一能往论文里写的正面结果：三 seed 同向变好，且方向可解释（生成深度先验被读进来了）"),
    ], "green")

    p.full("现在的位置（第 5 轮消融跑完，第 6 轮只整理文档）", [
        ("l", "已跑完：S5/S6（各 3 seed，两个都没用）、S7（3 seed，配对方向不一致）、S8（3 seed，−11.2%）"),
        ("l", "已归因：`id` 组量出 5.62% 的噪声地板；`nogen` 组去掉生成深度后比 E120 还差 12.60%，逐图 257:10"),
        ("l", "没做：`alpha` 冻结的对照、门控的监督信号、多层深度注入（S2 方向）；这些都要用户点头才动"),
        ("l", "这一本图册<b>只画方向二</b>；方向一的全部内容在 01-数据集.drawio"),
    ], "grey")
    return p


# ------------------------------------------------------------------ 方向二 第 2 页
def page_surgery_site():
    p = Page("m2p01", "02-手术插在哪：ultralytics 会把修改丢掉")
    p.title("02 手术插在哪 · 在 get_model() 里改，优化器和 EMA 才认这两个新参数",
            "对应文档 docs/02-模型缝合篇.md 三.1｜一次真实的踩坑")

    p.full("想当然的做法会静默失败", [
        ("l", "直觉写法：<font face=\"Consolas\">model = YOLO(权重)</font> → 把 "
              "<font face=\"Consolas\">model.model.model[0]</font> 换掉 → 开训"),
        ("l", "实际：<font face=\"Consolas\">Model.train()</font> 尾部会拿 yaml <b>重建一遍网络</b>再灌权重"),
        ("l", "结果：改过的层被覆盖回原样，<b>而且不报错</b>，只能从日志里看出来"),
    ], "red")

    p.full("为什么会重建（原样贴关键三行）", [
        ("l", "<font face=\"Consolas\" color=\"#b85450\">weights = None if pretrained is False else self.model</font>"),
        ("l", "<font face=\"Consolas\" color=\"#b85450\">self.trainer.model = self.trainer.get_model(weights=weights, cfg=self.model.yaml)</font>"),
        ("l", "yaml 里没有我加的层，所以重建出来的新网络里根本没有它；"
              "<font face=\"Consolas\">load_state_dict(strict=False)</font> 又不会报错，问题被完全掩盖"),
    ], "grey")

    p.flow([
        ("setup_model()", ["调 get_model()，网络在这里被建出来", "★ 手术只能插在这一步里面"]),
        ("to(device) 与属性设置", ["把模型搬到显卡、设类别数"]),
        ("_build_train_pipeline()", ["build_optimizer 在这里收集参数", "晚于这里，新参数进不了优化器"]),
        ("ModelEMA(model)", ["EMA 在这里复制一份", "晚于这里，EMA 里没有新参数"]),
        ("训练开始", ["到这里再改，一个参数都不会更新"]),
    ], color="blue", down="必 须 在 这 之 前")

    p.full("最后怎么落的", [
        ("l", "写一个 <font face=\"Consolas\">PoseTrainer</font> 子类，在 "
              "<font face=\"Consolas\">get_model()</font> 里 <font face=\"Consolas\">super()</font> 之后套一层"),
        ("l", "训练脚本只加两行接上它：<font face=\"Consolas\">trainer=make_trainer(kind)</font> 传给 "
              "<font face=\"Consolas\">model.train()</font>"),
        ("l", "文件：<font face=\"Consolas\">MultiYoloRGB/surgery_r2.py</font>（185 行）+ "
              "<font face=\"Consolas\">train_r2.py</font> 加两行"),
    ], "green")

    p.full("日志里怎么确认手术真的生效了", [
        ("l", "<font face=\"Consolas\">第一层卷积输入通道: 4</font> —— 说明 4 通道起点加载正确"),
        ("l", "<font face=\"Consolas\">结构手术: s5</font> —— 说明手术分支被走到了"),
        ("l", "<font face=\"Consolas\">[surgery] s5: 新增参数 4，总参数 2,914,912</font> —— 参数真的加上了"),
        ("l", "三行缺任何一行，都说明手术没生效，成绩不能拿来用"),
    ], "yellow")
    return p


# ------------------------------------------------------------------ 方向二 第 3 页
def page_s5_s6():
    p = Page("m2p02", "02-两个候选：S5 是对照，S6 才是改动")
    p.title("02 两个候选 · S5 数学上与基准等价（对照组），S6 才真的加了表达能力",
            "对应文档 docs/02-模型缝合篇.md 三.2 与 三.3")

    p.full("S5：4 个输入通道各乘一个可学习系数", [
        ("l", "代码三行：<font face=\"Consolas\">x * self.scale</font> 再进原卷积；"
              "<font face=\"Consolas\">scale</font> 是 4 个数的 Parameter，深度那路初值 1.0"),
        ("l", "为什么留着它：论文里要回答「你那点提升会不会只是重新参数化」"),
        ("l", "有这个对照组就能说：我做了个数学等价的改动，成绩没变；S6 变了，所以是 S6 的结构在起作用"),
    ], "yellow")

    p.full("推一遍就知道 S5 等价于什么", [
        ("l", "<font face=\"Consolas\">y = W · (s ⊙ x)</font> 等价于 <font face=\"Consolas\">y = W' · x</font>，"
              "其中 <font face=\"Consolas\">W'</font> 的第 j 列 = s_j 乘 W 的第 j 列"),
        ("l", "卷积是线性的，把输入乘一个数 = 把对应那一列权重乘这个数，<b>表达能力一点没变</b>"),
        ("l", "所以 S5 的<b>预期</b>就是「与基准差在噪声内」；"
              "如果它跑出明显差异，说明训练本身有问题，得停下来查 —— 这条本身就是健康检查"),
    ], "grey")

    p.full("S6：门控初值设成 0，让训练从基准出发", [
        ("l", "<font face=\"Consolas\">out = base(x) + gate * depth(x[:, 3:4])</font>，"
              "<font face=\"Consolas\">gate</font> 是 1 个标量，初值 0"),
        ("t", ["怎么定的", "为什么"],
         [["支路只吃第 4 通道", "想验证的是「深度单独提一次特征有没有用」，让它也吃 RGB 就分不清了"],
          ["Conv(1, c2, k=3, s=2)", "尺寸与主卷积输出对齐（640→320），直接相加不用改形状"],
          ["!门控是标量，初值 0", "!整个深度支路一个权重，训练完直接读数就是结论"]]),
    ], "blue")

    p.full("两个候选的参数增量", [
        ("t", ["代号", "改什么", "参数增量", "性质"],
         [["~S5", "~4 个输入通道各乘可学习系数", "~+4", "~对照组，数学上与基准等价"],
          ["!S6", "!第 0 层输出 + 门控 × 只看深度的支路", "!+177", "!真正加表达能力"],
          ["S2", "多层深度注入（未做）", "约 +5000", "下一步候选"],
          ["S1", "深度旁路双流（未做）", "约 +20000", "再下一步"]]),
        ("l", "177 = 1×16×3×3（卷积 144）+ 2×16（BN 32）+ 1（门控）"),
    ], "green")

    p.full("跑训练之前的四条自检（全部通过才开跑）", [
        ("t", ["检查", "结果"],
         [["!S5 系数 = 1.0 时输出 vs 基准", "!最大差 0.000e+00，逐位相同"],
          ["!S6 门控 = 0 时输出 vs 基准", "!最大差 0.000e+00，逐位相同"],
          ["三个文件 py_compile", "通过"],
          ["日志里三行确认（通道/手术名/参数增量）", "S5 已确认；S6 待跑"]]),
        ("l", "「初值输出与基准逐位相同」这条最要紧：训练起点与 D0 一模一样，"
              "变差就是真没用，变好就是干净提升，不用再争「是不是初始化不同」"),
    ], "green")

    p.full("参考过的论文（老师要求「看人家怎么缝合」）", [
        ("t", ["流派", "怎么接深度", "对我们的意义"],
         [["早融合", "深度拼第 4 通道，从第 0 层进", "就是我们现在做的，已做完"],
          ["密集融合 + 注意力", "两分支各提特征，每个尺度融一次", "主流，但两套骨干，146 张图扛不住"],
          ["动态权重", "网络按样本算两模态权重", "可作为 S6 的下一步"],
          ["!门控注入", "!深度特征过零初始化门加回 RGB", "!S6 直接照这个，改动小、有先例"],
          ["YOLO 直接改", "neck 上加融合模块", "结构最像，可当「我先例」引用"]]),
        ("l", "选零门控就是因为：初始等于原模型，只可能变好或不变，挑不出「你把它改坏了」这种毛病"),
    ], "blue")
    return p


# ------------------------------------------------------------------ 方向二 第 4 页
def page_s7_probe():
    p = Page("m2p03", "02-S5S6门控终值与S7架构探测")
    p.title("02 S5/S6 门控终值证实没学动；S7（洞掩码感知双深度融合）只做了架构探测",
            "对应文档 docs/02-模型缝合篇 三.9 与 三.10｜S7 的结果已另开一页（02-S7跑完了）")
    p.full("S5/S6 复盘：早停尺子 + 门控没长起来", [
        ("t", ["检查项", "S5", "S6"],
         [["评测加载", "best.pt", "best.pt"],
          ["best 来自第几轮", "24 / 41 / 37", "66 / 43 / 31"],
          ["3-seed 均值", "0.035615 (+15.19%)", "0.035384 (+14.44%)"],
          ["!门控终值", "scale 4 数（未读）", "!model.0.gate = −0.000761 / −0.000835 / +0.003019"]]),
        ("l", "S5/S6 仍是 patience=20 早停跑的，14~15% 混着早停噪声；"
              "S6 门控三个 seed 全在 0 附近 → 那 177 个参数基本原地不动。"),
    ], "yellow")
    p.full("S7 架构探测：P3/P4/P5 在哪", [
        ("l", "yolo26n-pose_4ch.pt 的 Pose26 在第 23 层，from=[16,19,22]，stride=[8,16,32]。"),
        ("t", ["融合点", "层号", "模块", "通道", "stride"],
         [["!P3", "!16", "!C3k2", "!256", "!8（最细，补小洞）"],
          ["P4", "19", "C3k2", "512", "16"],
          ["P5", "22", "C3k2", "1024", "32（最粗）"]]),
    ], "blue")
    p.full("5 通道输入：ultralytics 原生读不了图文件", [
        ("l", "base.py:153 <font face=\"Consolas\">cv2_flag = {1,3}.get(channels, IMREAD_UNCHANGED)</font>；"
              "base.py:275 <font face=\"Consolas\">im = np.load(fn)</font>（npy 缓存任意通道）、"
              "base.py:289 <font face=\"Consolas\">imread(f, flags=cv2_flag)</font>（图文件最多 4 通道）。"),
        ("l", "→ S7 喂 5 通道（RGB+真实+生成）要么走 npy 缓存，要么自定义 Dataset.load_image 读多图拼接。"),
    ], "grey")
    p.full("S7 想做的事 + 未测清单", [
        ("l", "大白话：多喂一张洞掩码，在 P3/P4 用门控学「这个像素信真实还是信生成」，"
              "正对着 K3 的发现（手臂侧 5.15% 洞率 + 系统性偏移）。"),
        ("l", "<b>已补齐</b>：新增参数 78,305、3-seed best/last NME、g_hole 与 gamma 终值 —— 见「02-S7跑完了」那一页。"),
    ], "red")
    return p


def page_s7_result():
    p = Page("m2p04", "02-S7跑完了-均值没赢过E120")
    p.title("02 S7（洞掩码感知双深度融合）跑满了 120 轮：2 个种子好 9~10%，第 3 个坏 23%",
            "对应文档 docs/02-模型缝合篇 三.11｜3 seed × 120 轮，89 张换人测试集，全部 89/89 命中")
    p.full("先看四组摆在一起：E120 才是 S7 的公平尺子", [
        ("l", "D0 是早停 20 轮的基准，E120 是同样跑满 120 轮的对照 —— S7 必须跟 E120 比，不能跟 D0 比。"),
        ("l", "黑线是 3 个种子的均值，每个点是一个种子。"),
    ], "blue")
    p.image(FIG_DIR / "s7-vs-e120.png", "四个组各 3 个种子；蓝虚线是 E120 的均值 0.029586", w=760)
    p.full("逐组数字", [
        ("t", ["组", "seed 0", "seed 1", "seed 2", "均值", "标准差", "组内跨度"],
         [["D0 基准（早停 20）", "0.037932", "0.028471", "0.026354", "0.030919", "0.006165", "43.93%"],
          ["!E120（跑满 120）", "!0.029975", "!0.029556", "!0.029228", "!0.029586", "!0.000374", "!2.55%"],
          ["S7 best", "0.027287", "0.026476", "0.036034", "0.029933", "0.005300", "36.10%"],
          ["S7 last", "0.026860", "0.027106", "0.034889", "0.029618", "0.004566", "29.89%"]]),
        ("l", "→ 均值口径：S7 best 比 E120 差 <b>+1.17%</b>，last 差 <b>+0.11%</b>；"
              "标准差从 0.000374 回到 0.0053/0.0046。"),
        ("l", "规模：参数 2,993,213（基准 2,914,908，<b>+78,305 / +2.69%</b>）；"
              "计算量 <b>7.89 vs 7.07 GFLOPs（+11.6%）</b>，640×640，torch FlopCounter 实测。"),
    ], "plain")
    p.full("同 seed 配对：2 胜 1 负，方向不一致 = 不能算赢", [
        ("t", ["配对", "seed 0", "seed 1", "seed 2", "配对均值"],
         [["S7 best vs E120", "!−8.97%", "!−10.42%", "?+23.29%", "?+1.30%"],
          ["S7 last vs E120", "!−10.39%", "!−8.29%", "?+19.37%", "?+0.23%"]]),
        ("l", "按「三 seed 同向才算」的纪律，这个结果只能写「没赢」，不能写「略好」。"),
    ], "yellow")
    p.full("门控与 gamma 停在初值：78,305 个新参数没被训练推动", [
        ("t", ["seed", "mean_g_hole（洞里门控开度）", "gamma16 均值", "gamma19 均值"],
         [["0", "0.1146", "0.0984（初值 0.1）", "0.0981（初值 0.1）"],
          ["1", "0.1000", "0.0997", "0.1001"],
          ["2", "0.2345", "0.1005", "0.0997"]]),
        ("l", "门控初值 bias=−2.0 → 开度约 0.119；三层终值全部贴着初值 → "
              "「让网络自己学该不该信生成深度」这件事，在现有监督信号下没学动。"),
    ], "red")
    p.full("训练收尾那次自动验证崩了，但训练本身是完整的", [
        ("l", "<font face=\"Consolas\">Optimizer stripped from ... last.pt, 17.3MB</font>／"
              "<font face=\"Consolas\">best.pt, 17.3MB</font> → 权重已正常落盘并 strip。"),
        ("l", "崩点是收尾的 <font face=\"Consolas\">AutoBackend.warmup</font>："
              "<font face=\"Consolas\">expected input[1, 2, 640, 640] to have 3 channels, but got 2</font>。"
              "120 轮全部跑完，评测走 eval_s7.py 绕过这条路。"),
    ], "grey")
    return p


def page_s8_result():
    p = Page("m2p05", "02-S8跑完了-三seed同向但门控没学动")
    p.title("02 S8（双深度-洞掩码坐标注意力）三个种子全部低于 E120，均值 −11.23%；但 alpha 贴初值",
            "对应文档 docs/02-模型缝合篇 三.12｜3 seed × 120 轮，89 张换人测试集，全部 89/89 命中")
    p.full("一句话结论：数字好看，机制没动", [
        ("l", "三个种子同向变好，这是方向 2 的第一次；但门控 alpha 没学动，"
              "所以这 11% <b>还不能归因给模块</b>。"),
        ("l", "E120 是唯一公平的尺子（同样跑满 120 轮）；D0 是早停 20 轮，不能拿来比。"),
    ], "green")
    p.image(FIG_DIR / "s8-vs-e120.png", "四个组各 3 个种子；蓝虚线是 E120 的均值 0.029586", w=760)
    p.full("逐组数字", [
        ("t", ["组", "seed 0", "seed 1", "seed 2", "均值", "标准差", "组内跨度"],
         [["D0 基准（早停 20）", "0.037932", "0.028471", "0.026354", "0.030919", "0.006165", "43.93%"],
          ["!E120（跑满 120）", "!0.029975", "!0.029556", "!0.029228", "!0.029586", "!0.000374", "!2.55%"],
          ["S8 best", "0.028278", "0.022674", "0.027836", "0.026263", "0.003116", "24.72%"],
          ["S8 last", "0.028741", "0.025869", "0.027844", "0.027484", "0.001469", "11.10%"]]),
        ("l", "均值口径：best 低 <b>11.23%</b>、last 低 <b>7.10%</b>；"
              "但标准差从 0.000374 涨到 0.003116，是 E120 的 <b>8.3 倍</b>。"),
    ], "plain")
    p.full("逐 seed 对比：三个种子方向一致", [
        ("t", ["对比", "seed 0", "seed 1", "seed 2", "逐图中位改善"],
         [["S8 best vs E120", "!−5.66%", "!−23.28%", "!−4.76%", "!67 / 80 / 63 张更好"],
          ["S8 last vs E120", "!−4.12%", "!−12.47%", "!−4.74%", "!（共 89 张）"]]),
        ("l", "S5/S6/S7 都有种子反向，S8 是第一次三个种子同向。"),
    ], "yellow")
    p.full("最难点 K3：均值降 22%，但有一个种子反而变差", [
        ("t", ["组", "K0", "K1", "K2", "K3", "K4", "K5", "K6"],
         [["E120 best", "18.56", "27.86", "14.83", "?51.47", "25.51", "27.48", "11.97"],
          ["S8 best", "26.65", "22.97", "14.83", "?40.15", "21.95", "19.95", "11.29"],
          ["S8 last", "21.36", "22.45", "13.94", "?47.91", "23.89", "24.78", "10.91"]]),
        ("l", "K3 逐 seed：s1 −52.8%、s2 −20.5%、<b>s0 反而 +6.9%</b> —— 不能说「K3 被修好了」。"),
        ("l", "K0 三个种子<b>全部变差</b>（+105.9% / +29.1% / +23.0%）：整张误差图被重排，不是单点修补。"),
    ], "plain")
    p.full("门控 alpha 终值：max 只有 ±3%，等于没学动", [
        ("t", ["量", "值", "说明"],
         [["初值 0.25·tanh(0.1)", "0.024917", "alpha 初值 0.1 对应的调制幅度"],
          ["六套权重 36 个数", "?0.020219 ~ 0.030066", "?没有一套离开初值区间"],
          ["每通道最大调制", "?±2.0% ~ ±3.0%", "?硬夹在 [0.75, 1.25] 之内，实际只用到边缘一点点"]]),
        ("l", "S6 门控终值 ≈ 0、S7 gamma ≈ 0.1、S8 alpha ≈ 0.1 —— 三次都是「给了参数但没学会」。"),
    ], "red")
    p.full("规模与自检：6,944 个参数，5 项全 PASS 才开跑", [
        ("l", "参数 2,914,908 → <b>2,921,852（+6,944，+0.24%）</b>；"
              "计算量 <b>10.29 → 10.29 GFLOPs（+0.0%）</b>（640×640，torch FlopCounter 实测）。"),
        ("l", "第 0 层零污染：conv0 的实际输入与 <b>x[:, :4]</b> 逐位相同（torch.equal = True）。"),
        ("l", "自检抓出真 bug：下游 conv_h/conv_w 全零初始化会把共享层梯度掐断（ca16_shared = 0）。"),
    ], "blue")
    p.full("没解决的和没做的", [
        ("l", "没有给 alpha 任何监督项 —— 门控学不动在 S6/S7/S8 连着出现三次。"),
        ("l", "缺一个「同结构 + alpha 冻结在初值」的等价对照，分不开「模块贡献」与「重训噪声」。"),
        ("l", "只 26 一代、只 3 seed、只在 hand_r2；只挂 P3/P4 两层，先验只在 12.75% 的洞里起作用。"),
    ], "grey")
    return p


def page_s8_ablation():
    """S8 消融归因页：关掉调制（id）/ 去掉生成深度（nogen）各 3 seed 的对照。

    这一页回答「S8 的 11% 到底是谁挣的」——结论是生成深度这一路，
    不是坐标注意力；id 组顺带把噪声地板量出来了（5.62%、跨度 41.00%）。
    版式按 2026-12 定稿标准：页面加宽到 1260、纵向间距 28。
    """
    p = Page("m2p06", "02-S8消融归因-去掉生成深度反而更差", w_full=1260, gap_y=28)
    p.title("02 S8 消融归因：收益主要来自生成深度这一路，不是坐标注意力",
            "对应文档 docs/02-模型缝合篇 三.13｜两组消融各 3 seed × 120 轮，89 张换人测试集，全部 89/89 命中")
    p.full("一句话结论", [
        ("l", "关掉调制（<b>id</b>，数学上等价于 E120）：best 均值 0.027925，只低 <b>5.62%</b>，"
              "但组内跨度 <b>41.00%</b> —— 这就是重训噪声地板。"),
        ("l", "去掉生成深度（<b>nogen</b>，调制照常）：best 均值 0.033315，"
              "比 E120 <b>还差 12.60%</b>，逐图 57:210 —— 深度先验才是主要来源。"),
    ], "green")
    p.image(FIG_DIR / "s8-ablation.png",
            "五组各 3 个种子（S8-open 是第 6 轮补的第五组）；蓝虚线是 E120 的均值 0.029586（best）/ 0.028881（last）", w=1260)
    p.full("三组消融各改了什么（full 之外的对照组）", [
        ("t", ["组", "改了什么", "跑之前的期望", "实测（best 均值 / 相对 E120）"],
         [["S8-full", "原版：调制 + 真实深度 + 生成深度 + 洞掩码", "—", "!0.026263 / −11.23%（3/3 更低）"],
          ["S8-id", "forward 直接 out × 1.0，注意力参数一个不用", "等价 E120，掉回 0.029586", "0.027925 / −5.62%（2/3 更低）"],
          ["S8-nogen", "调制照常，只把先验第 2 路（生成深度）置零", "增益消失，掉回 0.029586", "?0.033315 / +12.60%（1/3 更低）"],
          ["S8-open", "结构照常，幅度上限 0.25 → 1.0、alpha 初值 0.1 → 0.25", "放开后能学到更大的调制", "?0.028866 / −2.43%（2/3 更低）"]]),
        ("l", "三组同结构、同初始化、同超参（120 轮跑满、batch 4 / imgsz 640 / hsv 0 / fliplr 0 / mosaic 0）。"),
    ], "plain")
    p.full("五组总表（3 seed；S8-open 与 5-seed 定音见第 10 页）", [
        ("t", ["组", "best 逐 seed", "best 均值", "best std", "last 均值", "last std", "相对 E120（best）"],
         [["E120（4 通道基线）", "0.029975 / 0.029556 / 0.029228", "!0.029586", "!0.000374",
           "!0.028881", "!0.001679", "—"],
          ["S8-full", "0.028278 / 0.022674 / 0.027836", "0.026263", "0.003116", "0.027484", "0.001469", "!−11.23%（3/3）"],
          ["S8-id", "0.032743 / 0.027810 / 0.023222", "0.027925", "0.004762", "0.027882", "0.005720", "−5.62%（2/3）"],
          ["S8-nogen", "0.034310 / 0.029467 / 0.036170", "?0.033315", "0.003460", "0.030042", "0.002045", "?+12.60%（1/3）"],
          ["S8-open", "0.025930 / 0.028619 / 0.032050", "0.028866", "0.003067", "0.030706", "0.001662", "−2.43%（2/3）"]]),
    ], "plain")
    p.row([
        {"title": "逐图胜率（3 seed 共 267 张）", "items": [
            ("t", ["比较", "best", "last"],
             [["S8-full vs E120", "!210 : 57", "!175 : 92"],
              ["S8-id vs E120", "167 : 100", "140 : 127"],
              ["S8-nogen vs E120", "?57 : 210", "?91 : 176"],
              ["S8-full vs S8-id", "161 : 106", "144 : 123"],
              ["S8-full vs S8-nogen", "!257 : 10", "!203 : 64"]]),
        ], "color": "plain", "fs": 10},
        {"title": "K3（历史最难点）三组串起来", "items": [
            ("t", ["组", "K3 best", "K3 last"],
             [["E120", "51.47", "47.89"],
              ["S8-full", "!40.15（−22.0%）", "47.91"],
              ["S8-id", "45.84（−10.9%）", "50.43"],
              ["S8-nogen", "?63.44（+23.3%）", "56.34"]]),
            ("l", "切掉生成深度时，K3 比什么都不加还差。"),
        ], "color": "plain", "fs": 10},
    ])
    p.full("注意力图体检：有空间结构，没有幅度（89 张 × 3 seed best.pt）", [
        ("t", ["seed / 层", "a_h 均值", "a_h 空间 std", "a_w 空间 std", "scale 均值", "scale 空间 std", "scale 范围"],
         [["s0 层16", "0.493659", "0.083335", "0.066347", "0.987366", "0.002745", "0.9738 ~ 1.0168"],
          ["s0 层19", "0.499575", "0.099106", "0.076881", "0.987349", "0.003325", "0.9723 ~ 1.0174"],
          ["s1 层16", "0.503775", "0.088877", "0.075671", "0.987424", "0.003015", "0.9725 ~ 1.0149"],
          ["s1 层19", "0.500924", "0.086473", "0.076210", "0.987378", "0.003037", "0.9733 ~ 1.0169"],
          ["s2 层16", "0.505727", "0.082186", "0.065361", "0.987776", "0.002770", "0.9738 ~ 1.0129"],
          ["s2 层19", "0.502774", "0.089287", "0.072924", "0.987512", "0.003080", "0.9723 ~ 1.0165"]]),
        ("l", "a_h / a_w 的空间 std 有 0.065~0.099、逐像素铺满 0.05~0.98：不是常数 0.5。"),
        ("l", "但乘出来的 scale 只在 0.9723~1.0174（±2.7%）：图有结构，倍率是常数级的。"),
    ], "plain")
    p.row([
        {"title": "能说的", "items": [
            ("l", "生成深度先验是 S8 收益的主要来源：切掉它比 E120 差 12.60%，逐图 257:10。"),
            ("l", "id 组量出噪声地板：等价 E120 却低 5.62%，组内跨度 41.00%。"),
            ("l", "注意力确实算出非均匀图（空间 std 0.065~0.099），不是退化成常数。"),
            ("l", "小幅度有界调制是对的：放开上限到 ±100%（open）反而更差 +9.91%，K3 从 40.15 退到 53.24。"),
            ("l", "--mode 开关没污染原逻辑：full 的前向/反向与 fa2cde1 逐位相同，重评 0.028278 一致。"),
        ], "color": "green", "fs": 10},
        {"title": "不能说的", "items": [
            ("l", "不能说「坐标注意力有效」：full 比 id 只低 5.95%，小于 id 自身 41.00% 跨度，逐 seed 2 胜 1 负。"),
            ("l", "不能说「S8 的 −11.23% 是模块收益」：其中约 5.62% 已被 id 量成噪声。"),
            ("l", "不能说「生成深度能替代真实深度」：nogen 证的是「有它更好」。"),
            ("l", "不能说「nogen 更差 = 学会用深度了」：少了信息与恒零通道带偏，这一轮没拆开。"),
        ], "color": "red", "fs": 10},
    ])
    p.full("边界", [
        ("l", "只 26 一代、只 3 seed、只在 hand_r2；不外推到腹部 / 手心。"),
        ("l", "id 组在 mode_selfcheck 加入之前启动，日志里没有自检行；它的正确性由 test_s8_modes.py 的第 ② 组断言覆盖。"),
        ("l", "任务 1 只测了 best.pt（3 个）与层 16/19；last.pt 与第 0 层没测。"),
        ("l", "「生成深度有用」只在 5 通道 DH-CA 结构上验证过，不能反推数据方向（三.1~三.3 测的是另一件事）。"),
    ], "grey")
    return p


def page_s8_arch():
    """S8（DH-CA）结构原理图：一条主干 + 一个旁路先验，在层 16 / 层 19 上相遇。"""
    p = Page("m2p07", "02-S8网络结构-DH-CA 数据流怎么走")
    p.title("02 S8 结构原理 · 一条主干 + 一个旁路先验，在层 16 / 层 19 上调制",
            "对应文档 docs/02-模型缝合篇.md 三.12｜代码 s8_dh_ca.py（+6,944 参数、GFLOPs 7.08 → 7.09）")

    p.full("这张图回答三件事：谁进主干、谁变成先验、在哪里相遇", [
        ("l", "主干<b>仍然只吃 x[:, :4]</b>（RGB + 真实深度）—— 第 0 层的输入与 E120 <b>逐位相同</b>，这就是「零污染」"),
        ("l", "另外两路（真实深度、融合深度）加上洞掩码，被提成一份<b>先验</b>挂在第 0 层上，不参与主干卷积"),
        ("l", "先验在层 16（P3）和层 19（P4）上各用一次：<b>无参数下采样 + 坐标池化 + 1×1 共享卷积 + Sigmoid 门控</b>，乘到特征图上"),
    ], "blue")

    p.flow([
        ("① 输入：5 通道张量 (B, 5, 640, 640)",
         ["通道 0~2 = RGB｜通道 3 = real_d（真实深度）｜通道 4 = fused_d（融合深度）"]),
        ("② 第 0 层 CleanStemCacheWrapper（新增 0 参数，分两路）",
         ["主干：return base(x[:, :4]) —— 与 E120 逐位相同",
          "旁路：先验 = [real_d, fused_d, hole_mask=(real_d==0)]，挂在卷积上备用"]),
        ("③ Backbone + Neck（ultralytics Pose26 原样，一行没改）",
         ["层 0~15 逐级下采样，得到 P3 / P4 / P5 三个尺度"]),
        ("④ 层 16 DepthHoleCoordAttnWrapper（P3，C=64，mid=16）",
         ["先验 adaptive_avg_pool2d 到同尺寸（0 参数）",
          "u = [通道均值, 通道最大值, 先验三路]；沿 H、沿 W 各池化一次，拼起来过 1×1 共享卷积",
          "a_h / a_w 各过一次 Sigmoid；scale = 1 + 0.25·tanh(alpha)·(a_h·a_w − 0.5)·2 ∈ [0.75, 1.25]",
          "输出 = 特征 × scale（乘法残差，不改尺寸、不加层）"]),
        ("⑤ 层 19 DepthHoleCoordAttnWrapper（P4，C=128，mid=16）",
         ["结构与层 16 完全一样，只是通道数从 64 变成 128"]),
        ("⑥ 层 23 Pose26 Head",
         ["输出 7 个关键点的 (x, y, conf)"]),
    ], color=["blue", "green", "plain", "yellow", "yellow", "green"], w=760,
       down=["第 0 层分两路：主干 / 先验",
             "主干特征继续往下",
             "层 15 → 层 16（P3 尺度）",
             "P3 进 neck 融合",
             "P3 / P4 / P5 一起汇到 head"])

    p.row([
        {"title": "先验三路分别是什么", "color": "blue", "items": [
            ("l", "real_d：真实深度（绝对毫米）"),
            ("l", "fused_d：融合深度（洞里换成生成值）"),
            ("l", "hole_mask：哪些像素原来是洞"),
        ]},
        {"title": "为什么这么接（三句话）", "color": "green", "items": [
            ("l", "零污染：新通道不混进主干，不动 RGB 表示"),
            ("l", "就地调制：不改尺寸、不插新层，敏感处就地调"),
            ("l", "有界：scale 夹在 ±25%，最坏也不会崩"),
        ]},
    ])

    p.full("实际长出来什么样（直接读 checkpoint + 89 张测试图，不跑训练）", [
        ("t", ["指标", "实测", "怎么读"],
         [["alpha 初值", "0.024917", "= 0.25·tanh(0.1)"],
          ["alpha 终值（36 个数）", "0.020219 ~ 0.030066", "几乎没动：门控没学起来"],
          ["scale 实际范围", "0.972 ~ 1.017", "最大调制只有 ±2.7%"],
          ["!a_h / a_w 空间 std", "!0.065 ~ 0.099", "!不是常数 0.5，确实画出了非均匀图"],
          ["代价", "+6,944 参数（+0.24%）/ 7.08 → 7.09", "很便宜"]]),
    ], "yellow")

    p.full("三组同结构对照：收益主要来自「生成深度这一路」", [
        ("t", ["组", "先验里有什么", "scale", "best 3 seed 均值", "相对 E120"],
         [["!E120", "!—（4 通道基线）", "!—", "!0.029586", "!—"],
          ["!S8-full", "!真实 + 生成 + 洞掩码", "!正常调制", "!0.026263", "!−11.2%"],
          ["S8-id", "真实 + 生成 + 洞掩码", "≡ 1（关掉调制）", "0.027925", "−5.6%"],
          ["S8-nogen", "真实 + 洞掩码（去掉生成）", "正常调制", "?0.033315", "?+12.6%"]]),
        ("l", "S8-full vs S8-nogen 逐图 <b>257 : 10</b>（3 seed × 89 张 = 267 次配对）—— 这条证据最干净"),
        ("l", "S8-full vs S8-id 只差 5.95%，小于 id 组自身的 41.00% 跨度 → <b>不能把收益归给坐标注意力</b>"),
    ], "red")
    return p


def page_model():
    p = Page("m2p08", "02-第一轮撞的墙与候选清单")
    p.title("02 起点 · 第一轮在结构上撞过的墙，决定了这次只敢动第 0 层",
            "对应文档 docs/02-模型缝合篇.md 一.2 与 二.1")

    p.full("第一轮在结构上撞过的墙（这些是方向 2 的起点）", [
        ("t", ["动的地方", "结果", "命中"],
         [["?删掉第 6 层", "?完全崩", "?0/100"],
          ["删掉第 8 / 9 / 10 层", "误差 28 / 51 / 24", "改了就没法用"],
          ["!第 1 层输出 ×0.5", "!误差掉 14.9%", "!100/100"],
          ["第 1 层 ×0.25 / ×0.40", "×0.25 崩，×0.40~0.50 最好", "12 张 / 97~100"]]),
        ("l", "结论：<b>不能删层，只能调权重</b>；第 0 层（也就是深度进来的那一层）是最敏感的地方"),
    ], "red")

    p.full("候选清单，按「先做最小的」排序（状态已更新到第 5 轮跑完）", [
        ("t", ["编号", "改什么", "参数量", "成绩（best 3 seed 均值）", "状态"],
         [["S5", "4 个输入通道各乘可学习系数（对照）", "+4", "0.035615 ± 0.004893", "✅ 没赢；它「更差 20.4%」证明噪声有这么大"],
          ["S6", "第 0 层输出 + 零门控 × 深度支路", "+177", "0.035384 ± 0.001945", "✅ 只比 S5 好 0.65% ≈ 零"],
          ["S7", "五通道 + 层 11/16/19 注入 + 门控融合", "+78,305", "0.029933 ± 0.005300", "✅ 配对方向不一致 = 没测准"],
          ["!S8", "!第 0 层提先验 + 层 16/19 DH-CA", "!+6,944", "!0.026263 ± 0.003116", "!✅ 唯一三 seed 同向，−11.2%"],
          ["S2", "多层深度注入，neck 前再喂一次深度", "—", "未做", "⬜ 未做（S7/S8 已在层 16/19 试过一次）"],
          ["S1", "深度单独走浅分支，P3/P4 融合", "—", "未做", "⬜ 未做"],
          ["S3", "C2f 里加 CBAM / SE", "—", "未做", "⬜ 未做"],
          ["S4", "换 head：SimCC（回归换成分类）", "—", "未做", "⬜ 未做"]]),
        ("l", "判据：<b>必须同时报参数量与 GFLOPs</b>，不然分不清是结构好还是参数变多"),
        ("l", "S8 的详细结构与成绩另有专页（S8 网络结构原理图 / S8 成绩 / S8 消融归因）"),
    ], "green")

    p.full("为什么先做最小的这两个，而不是直接上 S2 / S1", [
        ("l", "① 只有 146 张训练图，任何「加分支」都有过拟合风险，先做极轻的探路"),
        ("l", "② 两个加起来 90 行、参数 +181，是能想到的最小改动；先看这么小的改有没有用，再决定要不要上大的"),
        ("l", "③ S6 的零门控写法起点等于基准，最容易证伪 —— 论文里这种「干净提升」最好写"),
    ], "blue")

    p.full("边界（这一页不作结论）", [
        ("l", "S5 即使跑出差异也不代表深度有用，它只是对照组 —— 事后证明它「更差 20.4%」正是噪声本身"),
        ("l", "S8 的 −11.2% <b>不能全归给模块</b>：`id` 等价对照量出 5.62% 是重训噪声，剩下 4~6% 才可能与模块有关"),
        ("l", "S1~S4 是<b>没做</b>，不是「没效果」"),
    ], "grey")
    return p


def page_paper_material():
    """第 7 轮论文素材页：定性对比图 + 注意力热力图 + 推理速度实测。

    这一页回答「论文里能贴什么图、代价多大」——0 训练、只读前向。
    两张图铺满页宽，文字只留结论和口径说明，细节回链 docs/02 三.15。
    """
    p = Page("m2p10", "02-视觉对比与推理速度（论文素材）", w_full=1260, gap_y=28)
    p.title("02 论文素材：四张难图 + 注意力热力图 + 一段 8% 的延迟代价",
            "对应文档 docs/02-模型缝合篇 三.15｜第 7 轮 0 训练、只读前向；权重统一用 seed 1 的 best.pt")
    p.full("一句话结论", [
        ("l", "同 seed、同图、同口径逐张比对：S8-full 在四张最难图上 NME 低 <b>35%~50%</b>、K3 低 <b>51%~57%</b>。"),
        ("l", "注意力闸门 <b>有空间结构</b>（std/mean 约 5%），但洞内/洞外只有 <b>0.953~0.961</b>——没沿洞边缘成形。"),
        ("l", "纯 GPU 单帧 <b>+8.04%</b>（1.8697 → 2.0200 ms）；逐次同步口径测出的「S8 快 22%」是主机假象。"),
    ], "green")
    p.image(FIG_DIR / "qualitative_e120_vs_s8.png",
            "四行 = 四张洞率最高的难图｜左列真实深度 + 洞区红标，中列 E120 预测 7 点与 GT 连线，右列 S8-full（200 dpi）",
            w=1160)
    p.image(FIG_DIR / "s8_attn_heatmap.png",
            "层 16（P3，80×80）与层 19（P4，40×40）闸门 a_h·a_w 回插原图｜右列红点 = 真实深度无效像素（洞掩码）",
            w=1160)
    p.full("四张代表图的逐图数据（挑图规则：洞率 > 16% + E120 的 K3 误差大 + S8 明显更好）", [
        ("t", ["#", "原图（s5，省略扩展名）", "洞率", "E120 NME", "S8 NME", "E120 K3", "S8 K3", "K3 改善"],
         [["1", "color_2026_07_28_20_10_17_073888", "18.63%", "0.054875", "!0.027653", "120.8851 px", "!51.5597 px", "!−57.35%"],
          ["2", "color_2026_07_28_20_10_13_078866", "19.14%", "0.042717", "!0.027632", "83.0746 px", "!39.5777 px", "!−52.36%"],
          ["3", "color_2026_07_28_20_10_17_384344", "17.19%", "0.040959", "!0.023505", "85.4668 px", "!39.5612 px", "!−53.71%"],
          ["4", "color_2026_07_28_20_10_17_696591", "16.44%", "0.042478", "!0.024305", "95.5157 px", "!46.3985 px", "!−51.42%"]]),
        ("l", "原始逐图数据：runs/r2_eval/qualitative_picks.csv（seed 1 的 best.pt）。"),
    ], "plain")
    p.row([
        {"title": "推理速度（runs/r2_eval/fps_bench.csv）", "items": [
            ("t", ["模型", "精度", "口径 A：逐次同步", "口径 B：CUDA Graph"],
             [["E120", "fp32", "30.4609 ± 9.3653 ms", "!1.8697 ms（534.86 FPS）"],
              ["E120", "fp16", "26.8114 ± 0.9266 ms", "1.9145 ms（522.34 FPS）"],
              ["S8-full", "fp32", "23.6213 ± 0.6960 ms", "?2.0200 ms（495.04 FPS）＋8.04%"],
              ["S8-full", "fp16", "29.4431 ± 2.6367 ms", "2.0429 ms（489.49 FPS）＋6.71%"]]),
            ("l", "口径 A 不能用来说快慢：CUDA 每帧只占 1.94 ms，CPU 侧要 32 ms（一帧约 390 个 kernel）。"),
        ], "color": "plain", "fs": 10},
        {"title": "闸门洞内/洞外（同四张图前三张）", "items": [
            ("t", ["图", "层 16 均值 ± std", "洞内/洞外", "层 19 均值 ± std", "洞内/洞外"],
             [["1", "0.247016 ± 0.012037", "0.958376", "0.249080 ± 0.006205", "0.994075"],
              ["2", "0.246886 ± 0.011008", "0.960625", "0.249098 ± 0.006154", "0.994398"],
              ["3", "0.247282 ± 0.012066", "0.953099", "0.249309 ± 0.006587", "0.994787"]]),
            ("l", "统计文件：runs/r2_eval/s8_attn_heatmap_stats.csv。"),
        ], "color": "plain", "fs": 10},
    ])
    p.row([
        {"title": "能说的", "items": [
            ("l", "四张最难图上 NME 与 K3 都接近腰斩（−35%~−57%），是逐图 CSV 挑出来的实图。"),
            ("l", "代价清楚：参数 +0.24%、GFLOPs +0.1%，但纯 GPU 单帧 +8.04%（访存而非参数瓶颈）。"),
            ("l", "闸门不是常数：空间 std/mean 约 5%（层 16）、2.5%（层 19），图上能看到手指轮廓的亮暗。"),
        ], "color": "green", "fs": 10},
        {"title": "不能说的", "items": [
            ("l", "不能说「注意力学会聚焦空洞」：洞内/洞外 0.953~0.961，与洞的位置基本无关。"),
            ("l", "不能说「S8 推理更快」：−22.45% 是主机提交瓶颈造成的假象，纯 GPU 是 +8.04%。"),
            ("l", "不能说「FP16 能加速」：实测 fp16 反而慢 2.4%（1.9145 vs 1.8697 ms）。"),
            ("l", "不能说「四张图代表整体」：这是定性素材，整体结论看第 10 页的 445 对配对检验。"),
        ], "color": "red", "fs": 10},
    ])
    return p


def page_r10_backbone():
    """第 10 轮跨骨干复验：同一个 DH-CA 挂到 v8 / v11 / v26，只有 26 赢。

    这一页回答「S8 是不是通用模块」——结论是不是：v8 持平，v11 直接训崩。
    数字直读 runs/r2_eval/r10_core_table.csv 与 r10_keypoints.csv。
    """
    p = Page("m2p11", "02-第10轮-跨骨干复验-只有26代吃得进", w_full=1260, gap_y=28)
    p.title("02 第 10 轮跨骨干：同一个外挂挂到 v8 持平、挂到 v11 反而训崩",
            "对应文档 docs/02-模型缝合篇 三.16｜三代各 3 seed × 120 轮，89 张换人测试集，全部 89/89 命中")
    p.full("一句话结论", [
        ("l", "v26n-pose：E120 0.030777 → S8 <b>0.028757</b>，<b>−6.56%</b>，逐图 195:72。"),
        ("l", "v8n-pose：0.028023 → 0.028473，<b>+1.61%</b>，逐图 134:133 —— 基本持平，参数白加。"),
        ("l", "v11n-pose：0.031744 → 0.037219，<b>+17.25%</b>；seed0 直接 0.045108 —— 训崩。"),
        ("l", "所以 S8 是<b>面向 YOLO26n-pose 这个「端到端无 DFL」架构的专属改进</b>，不是通用模块。"),
    ], "green")
    p.full("三代同表（best 3 seed；数字来自 r10_core_table.csv）", [
        ("t", ["骨干", "E120 均值±std", "S8 均值±std", "Δ(best)", "逐图胜:负", "参数增量", "GFLOPs 变化", "FPS(口径B)"],
         [["v26n-pose（本案主模型）", "0.030777 ± 0.002524", "!0.028757 ± 0.005177", "!−6.56%", "!195 : 72", "+6,944", "7.09 → 7.09", "534.86 → 495.04"],
          ["v8n-pose", "0.028023 ± 0.002429", "0.028473 ± 0.002444", "+1.61%", "134 : 133", "+6,944", "8.46 → 8.46", "817.38 → 738.46"],
          ["v11n-pose", "0.031744 ± 0.001783", "?0.037219 ± 0.007595", "?+17.25%", "?80 : 187", "+6,944", "6.81 → 6.81", "714.57 → 642.38"]]),
        ("l", "同一套开关（--mode full）、同一份 5 通道 regimen、同一个损失；唯一的变量是骨干。"),
    ], "plain")
    p.full("逐 seed 明细：v11 的三个种子没有一个站住", [
        ("t", ["组", "seed0", "seed1", "seed2", "均值", "相对 E120"],
         [["v26 E120", "0.029975", "0.033947", "0.028408", "0.030777", "—"],
          ["v26 S8", "!0.028278", "!0.022674", "0.035318", "!0.028757", "!−6.56%（2/3 更低）"],
          ["v8 E120", "0.026239", "0.027532", "0.030299", "0.028023", "—"],
          ["v8 S8", "0.028746", "0.029357", "0.027316", "0.028473", "+1.61%（1/3 更低）"],
          ["v11 E120", "0.028513", "0.029236", "0.037484", "0.031744", "—"],
          ["v11 S8", "?0.045108", "?0.037712", "0.028836", "?0.037219", "?+17.25%（1/3 更低）"]]),
        ("l", "v11 的 seed0 = 0.045108，是三个 seed 里最差的一次；E120 在 v11 上反而更稳。"),
    ], "plain")
    p.row([
        {"title": "注入点是动态量出来的（不写死层号）", "items": [
            ("t", ["骨干", "P3（层 / 通道 / 尺寸）", "P4（层 / 通道 / 尺寸）"],
             [["v8n-pose", "层 15 / 64 / 80×80", "层 18 / 128 / 40×40"],
              ["v11n-pose", "层 16 / 64 / 80×80", "层 19 / 128 / 40×40"],
              ["v26n-pose", "层 16 / 64 / 80×80", "层 19 / 128 / 40×40"]]),
            ("l", "做法：读 head.f + 前向钩子量特征图尺寸，再按 P3/P4 定位。"),
        ], "color": "plain", "fs": 10},
        {"title": "为什么只有 26 吃得住（本轮只能说到证据层）", "items": [
            ("l", "26 是端到端无 DFL：框边界不进分类分支，特征更「干净」，小外挂能接住。"),
            ("l", "v8 有 DFL 分支，同一个外挂只够把均值拉平，没带来增益。"),
            ("l", "v11 内部含全局注意力式结构，与旁路强加的空间调制打架 → seed0 直接崩。"),
            ("l", "这条是机制假设，不是证明：本轮只验证了「能用/不能用」，没拆内部。"),
        ], "color": "grey", "fs": 10},
    ])
    p.row([
        {"title": "能说的", "items": [
            ("l", "DH-CA 在 26 上 −11.23%（5 seed 定音口径），在 v8 上持平、在 v11 上训崩。"),
            ("l", "注入点可以自动解析：三代 P3/P4 分别是 15/18、16/19、16/19，不需要改代码。"),
            ("l", "「通用模块」这个说法被本轮否掉了，论文只能写「26 代专属」。"),
        ], "color": "green", "fs": 10},
        {"title": "不能说的", "items": [
            ("l", "不能说「S8 在任意 YOLO 上都有效」：v8 持平 +1.61%，v11 差 17.25%。"),
            ("l", "不能说「不行是因为骨干太弱/太强」：本轮没做消融，只有结果没有归因。"),
            ("l", "不能说「v11 的参数选择已最优」：训崩的 seed0 也可能是超参不匹配，未查。"),
            ("l", "不能说「换成 26 之外也能上论文」：论文主线只报 26。"),
        ], "color": "red", "fs": 10},
    ])
    return p


def page_r11_r13():
    """第 11 轮几何 Loss + 第 13 轮半监督：两条「想继续提分」的路，都被否了。"""
    p = Page("m2p12", "02-第11+13轮-几何约束与半监督都没走通", w_full=1260, gap_y=28)
    p.title("02 第 11+13 轮：想继续提分的两条路，一条是手骨架约束、一条是老师带学生",
            "对应文档 docs/02-模型缝合篇 三.17 / 三.18｜两组都是 3 seed × 120 轮，89 张换人测试集")
    p.full("一句话结论", [
        ("l", "R11 几何拓扑 Loss：K0（虎口）被压到 <b>16.76 px</b>（全项目最低），但 K3 从 40.15 退到 <b>50.33</b>、"
              "K6 从 11.29 退到 18.22，总 NME <b>+16.26%</b> —— 误差只是搬家，没有变少。"),
        ("l", "R13 半监督伪标签：189 帧（占训练集 56.4%）混进去后，K0 −27.55%、K2 −38.66%，"
              "但 K3 <b>+32.22%</b>，S8_Semi 相对 S8-full <b>+6.32%</b> —— 老师和学生在难图上一起错。"),
        ("l", "两条都<b>不采纳</b>：论文报总 NME，单点变好不能抵消总点变差。"),
    ], "green")
    p.full("R11：几何项把哪几个点拉好了、又拉坏了谁（best，3 seed 中位像素误差）", [
        ("t", ["组", "总 NME", "相对 S8-full", "K0", "K2", "K3", "K6"],
         [["S8-full（原版）", "!0.026263", "—", "24.78", "14.33", "!49.26", "!12.19"],
          ["S8 + Geo_low（λ=0.69）", "0.030533", "?+16.26%", "!16.76", "14.56", "?50.33", "?18.22"],
          ["S8 + Geo_high（λ=2.42）", "0.030777", "?+17.19%", "18.41", "15.20", "?58.71", "10.77"]]),
        ("l", "λ 是标定出来的：几何项 / pose 项约 10.85%（low）和 19.08%（high），见 r11_geo_calib.csv。"),
        ("l", "推理代价为零：几何项只在训练损失里，评测 FPS 与 GFLOPs 都不变（509 FPS）。"),
    ], "plain")
    p.full("R13：伪标签把误差从 K0/K2 搬到了 K3（best，相对同结构基线）", [
        ("t", ["组", "总 NME", "相对同结构基线", "K0", "K2", "K3", "K6"],
         [["E120", "0.031661", "—", "18.56", "14.83", "51.47", "11.97"],
          ["E120_Semi（老师版）", "0.030213", "−4.57%", "!15.64（−15.75%）", "!12.66（−14.63%）", "?59.26（+15.12%）", "!9.35（−21.92%）"],
          ["S8-full", "!0.028485", "—", "24.78", "14.33", "!49.26", "12.19"],
          ["S8_Semi（学生版）", "0.027923", "?+6.32%", "!19.30（−27.55%）", "!9.10（−38.66%）", "?53.08（+32.22%）", "9.83（−12.99%）"]]),
        ("l", "189 帧来自 s7/s9/s11 三台右手录像，由 5 个 E120 教师投票、按教师间 σ 筛可靠性（门槛 0.0124）。"),
        ("l", "test 集没被污染：把 e120_26_s0 拿去跑 semi 数据集的 test，NME 与 hand_r2 完全相同（0.029974893197679722）。"),
    ], "plain")
    p.row([
        {"title": "R11 为什么整体更差（人话）", "items": [
            ("l", "骨架先验逼模型把 8 条边都拉成固定长度比例 —— 好认的 K0 和难认的 K3 被绑在一起拉扯。"),
            ("l", "结果 K0 得到保护，K3/K6 被迫为它让路，总误差反而更大。"),
            ("l", "这也说明：手背的难点不在「形状不像手」，而在「K3 那块没有纹理」。"),
        ], "color": "grey", "fs": 10},
        {"title": "R13 为什么变差（人话）", "items": [
            ("l", "伪标签是 5 个老模型的「多数票」，在它们都看不清的 K3 上，票投出来的也是错的。"),
            ("l", "学生把这批错答案当标准教材学，K3 反而更糟（+32.22%）。"),
            ("l", "K0/K2 变好是因为这两点教师看得准 —— 属于「已经会的东西重复练」。"),
        ], "color": "grey", "fs": 10},
    ])
    p.row([
        {"title": "能说的", "items": [
            ("l", "手骨架几何约束能把 K0 压到 16.76 px，是全项目该点的最低值。"),
            ("l", "但总 NME 上升 16.26%，说明手背任务的瓶颈不在「姿态先验缺失」。"),
            ("l", "伪标签扩数据在「教师都看得清」的点上有效，在 K3 上会放大错误（确认偏误）。"),
            ("l", "两条路都不花推理代价，问题出在监督信号本身，不是学费。"),
        ], "color": "green", "fs": 10},
        {"title": "不能说的", "items": [
            ("l", "不能说「几何 Loss 没用」：它在 K0/K2 上明确有效，只是总账不合算。"),
            ("l", "不能说「半监督不公平」：教师、学生、数据都按同一口径跑，问题在标签质量。"),
            ("l", "不能说「K3 无解」：本轮只试了「骨架约束」和「伪标签」两种，别的手段未测。"),
            ("l", "不能说「换大模型就能救 K3」：本轮没做，也不在论文范围。"),
        ], "color": "red", "fs": 10},
    ])
    return p


def page_r12_r14():
    """第 12 轮手心跨人 + 第 14 轮空洞压测：一脚踢到物理边界，一脚踩到鲁棒性底线。"""
    p = Page("m2p13", "02-第12+14轮-手心静音与空洞压测", w_full=1260, gap_y=28)
    p.title("02 第 12+14 轮：换到手心外挂自动静音；实采深度被挖空时它真的顶上了",
            "对应文档 docs/02-模型缝合篇 三.19 / 三.20｜手心 100 张跨人、空洞压测 13 个封板权重 0 训练")
    p.full("一句话结论", [
        ("l", "手心（<b>6 关键点</b>、100 张跨人）：4 通道全零就能到 <b>0.131942</b>，DH-CA 只到 0.133773（+1.39%，0/3 赢）。"),
        ("l", "推理期把生成深度整路置零：6 组权重只差 <b>−0.03% ~ +0.04%</b> —— 无起伏场景下旁路<b>自适应静音</b>。"),
        ("l", "空洞压测：贴近真实的连续块遮挡（B 协议）全程 89/89，S8 稳赢 <b>−8.40% / −8.93%</b>；"
              "实采全清空（A_100）S8 仍以 <b>228:39（−21.38%）</b> 碾压拔掉生成深度的 nogen。"),
        ("l", "一句话：<b>它不硬灌噪声，但真到没有深度时能兜底。</b>"),
    ], "green")
    p.full("手心：三套数据 × 三个 seed，最好的方案是「根本不用深度」", [
        ("t", ["组（best 3 seed）", "NME 均值±std", "相对 4 通道全零", "相对 3 通道 RGB", "命中"],
         [["palm_RGB（3 通道纯彩色）", "0.134870 ± 0.007116", "?+2.22%", "—", "100/100"],
          ["palm_zero_E120（第 4 路恒 0＝空转）", "!0.131942 ± 0.001330", "—", "−2.17%", "100/100"],
          ["palm_E120（真实深度）", "0.132763 ± 0.004599", "0.62%（2/3）", "−1.56%", "100/100"],
          ["palm_S8_full（DH-CA）", "0.133773 ± 0.002544", "?+1.39%（0/3）", "−0.81%", "100/100"],
          ["palm_S8_nogen（拔掉生成深度）", "?0.142314 ± 0.015211", "?+7.86%", "?+5.52%", "100/100"]]),
        ("l", "手心关键点 6 个（拇指根/食指根/中指根/无名指根/小指根/指尖），与手背 7 点不是一套，评测必须 --kpt 6。"),
        ("l", "误差结构：K1 指尖 193.5 px、K2 食指根 165.2 px —— 掌心纹理太像，深度帮不上。"),
    ], "plain")
    p.full("手心：推理期把某一路深度整路置零，模型几乎不动（runs/r2_eval/palm_sens.csv）", [
        ("t", ["组", "把生成深度置零", "把实采深度置零"],
         [["palm_S8_full", "−0.03% ~ +0.04%", "−0.21% ~ +3.64%"],
          ["palm_S8_nogen", "0.00%（本来就是零）", "−0.80% ~ +7.61%"],
          ["palm_E120", "± 0.00%（没接生成深度）", "+8.78% ~ +13.01%"]]),
        ("l", "对比手背：手背 DH-CA 上把生成深度置零 = +26.85%（→ nogen）。手心几乎没反应。"),
        ("l", "机制解释：手心摊平在桌上，关键点间深度起伏只有手背的 1/3（122~142mm vs 408mm），深度图近似常数图，旁路算出接近 1 的 scale。"),
    ], "plain")
    p.image(FIG_DIR / "r14_hole_stress_curve.png",
            "13 个封板权重 × 8 档退化：随机丢点（A 协议）非单调，连续块（B 协议）全程稳", w=1160)
    p.full("空洞压测：两套协议一句话说清（r14_hole_stress_agg.csv / r14_hole_stress_winrate.csv）", [
        ("t", ["协议", "洞率", "E120", "S8-full", "S8-nogen", "S8 vs E120", "命中"],
         [["A_0（原始）", "14.22%", "0.031661", "!0.028485", "0.033316", "!−10.03%（345:100）", "89/89"],
          ["A_50（随机半残）", "57.11%", "?0.041709", "!0.033271", "?0.041722", "!−20.23%", "?4~60 / 89"],
          ["A_100（随机全清空）", "100%", "0.032623", "!0.030858", "?0.035497", "!−5.41%（277:168）", "89/89"],
          ["B_25（连续块 25%）", "23.67%", "0.035800", "!0.032791", "0.034585", "!−8.40%（294:151）", "89/89"],
          ["B_50（连续块 50%）", "33.10%", "0.037295", "!0.033964", "0.036472", "!−8.93%（252:193）", "89/89"]]),
        ("l", "A 协议非单调：半残雪花比全瞎更致命（训练没见过这种分布外噪声）；B 协议贴近真实反光，全程不掉框。"),
        ("l", "A_100 上 S8-full vs S8-nogen：228:39（−21.38%）—— 实采没了，生成深度支路兜底。"),
    ], "plain")
    p.row([
        {"title": "能说的", "items": [
            ("l", "DH-CA 的收益依赖「关键点间深度起伏」：手背 7 点间差 408mm，手心 6 点间只有约 122~142mm。"),
            ("l", "在手心这类无起伏场景，旁路自动贴近恒等（推理期置零几乎 0 变化），不强行引入噪声。"),
            ("l", "连续块遮挡（更贴近真实反光）下 S8 全程领先 8~9%，命中不掉。"),
            ("l", "实采深度完全缺失时，生成深度支路仍能把 NME 压在 0.030858（vs nogen 0.035497）。"),
        ], "color": "green", "fs": 10},
        {"title": "不能说的", "items": [
            ("l", "不能说「手心也证明有效」：palm_S8_full 相对全零基线 +1.39%，0/3 赢。"),
            ("l", "不能说「手心失败 = 方法失败」：这是物理边界（关键点间无深度起伏），不是实现问题。"),
            ("l", "不能说「A 协议的数字能当鲁棒性证明」：半残档命中掉到 4/89，NME 不可比。"),
            ("l", "不能说「S8 在所有缺失档位都赢」：A_25 上 S8 的命中数 0~89、跨度极大。"),
        ], "color": "red", "fs": 10},
    ])
    return p


def page_p03_global():
    """P03 全局干预：审计门禁、基线与阴性对照、深度干预、结论边界。"""
    p = Page("m2p15", "16-P03-固定权重深度干预",
             w_full=1180, margin_x=60, top=30, page_width=1300, gap_y=24)
    p.title("P03｜固定权重深度干预：预测响应 ≠ 定位收益",
            "对应文档：docs/08-第二章-B01第五路深度来源.md §五｜固定权重 · hand_r2 val 30 帧 · 3 seed × best/last｜不训练、不改权重或标签")
    p.hflow([
        ("① 审计门禁", ["p03_audit_02 · AUDIT_PASS", "数据、权重、标签指纹通过"]),
        ("② 基线与对照", ["T0 / T0-R 重复 / nogen 阴性对照", "A 组 T2、T4 精确不变"]),
        ("③ 深度干预", ["T1 / T2 / T3 全局错帧", "T5 / T6 洞内替换"]),
        ("④ 汇总结论", ["有预测响应 ≠ 定位收益", "仅限固定权重的验证集"]),
    ], color=["blue", "green", "yellow", "plain"], gap=86,
       labels=["准入", "冻结", "读出"])
    p.row([
        {"title": "干预只改深度输入（其余固定）", "items": [
            ("l", "同一批 30 张 hand_r2 val；RGB、标签、模型权重、评估口径不变。"),
            ("l", "T1 第 4 路换错帧；T2 第 5 路换错帧；T3 第 4+5 路用同一错帧；T4 第 5 路全零。"),
            ("l", "D 组：T5 洞内第 5 路清零（洞外保留）；T6 洞内第 5 路换另一帧纯生成深度（洞外保留）。"),
        ], "color": "blue", "fs": 11},
        {"title": "阴性对照与样本口径", "items": [
            ("l", "T0-R 是独立复制的重复推理；p03_audit_02 通过。"),
            ("l", "A 组（nogen）T2/T4 与 T0 逐项为 0；T3 与同 offset 的 T1 一致。"),
            ("l", "正式全量：30 帧 × 3 seed × best/last；每项 30/30 命中、210 个有效点。"),
        ], "color": "green", "fs": 11},
    ])
    p.row([
        {"title": "T1｜第 4 路错帧", "items": [
            ("l", "30/30 条件三 seed ΔNME 全为正。"),
            ("l", "最大预测位移 41.4 px。"),
        ], "color": "yellow", "fs": 10},
        {"title": "T2 / T4｜第 5 路变化", "items": [
            ("l", "A 组精确为 0；B/C/D 仅微小响应。"),
            ("l", "三 seed 同号不足：5/18、2/6；方向不稳。"),
        ], "color": "plain", "fs": 10},
        {"title": "T3｜两路同时错配", "items": [
            ("l", "24/24 条件三 seed ΔNME 全为正。"),
            ("l", "最大位移 41.4 px；与 T1 同量级。"),
        ], "color": "yellow", "fs": 10},
        {"title": "T5 / T6｜洞内替换", "items": [
            ("l", "D 组仅微小响应；T6 最大位移 <0.02 px。"),
            ("l", "不能写成生成补洞的稳定收益。"),
        ], "color": "red", "fs": 10},
    ])
    p.row([
        {"title": "能说", "items": [
            ("l", "固定权重下，预测对第 4 路真实深度错帧敏感；T1/T3 三 seed 方向一致。"),
            ("l", "A 组阴性对照通过；T2/T4 精确不变，T3 与 T1 一致。"),
        ], "color": "green", "fs": 11},
        {"title": "不能说", "items": [
            ("l", "输入变化 / 预测响应 ≠ 定位改善；不得宣称生成深度带来稳定收益。"),
            ("l", "固定权重、同一验证集：不证明泛化、独立 test 或部署收益。"),
        ], "color": "red", "fs": 11},
    ])
    p.full("阶段状态与证据入口", [
        ("l", "A-1 工具与 A-1-R1 统计/测试 → A-2-R1 审计通过 → A-3 smoke 参数拒绝（退出 2，推理 0）→ A-3-R1 10 次单组 2 帧 smoke → A-4 正式全量 COMPLETE（10260/10260；sanity 191/191）。"),
        ("l", "证据：runs/p03_global/p03_audit_02/；runs/p03_global/p03_global_01/（seed_aggregate.csv / summary.csv / sanity_checks.csv / t6_self_check.csv）；smoke 不计入正式结果。"),
    ], "grey", fs=10)
    return p


def make_file(pages):
    """把若干页拼成一个 mxfile 字符串。"""
    body = "".join(p.xml() for p in pages)
    return ('<mxfile host="app.diagrams.net" modified="2026-12-07T00:00:00.000Z" '
            'agent="render_drawio_round2.py" version="24.0.0" type="device">'
            + body + "</mxfile>")


def merge_existing_drawio(out, pages):
    """已有图册按字节保留全部已有页，只补缺失页并更新 mxfile 的 pages 计数。"""
    if not out.is_file():
        out.write_text(make_file(pages), encoding="utf-8")
        return len(pages), len(pages)
    data = out.read_bytes()
    text = data.decode("utf-8")
    existing_ids = set(re.findall(r'<diagram\b[^>]*\bid="([^"]+)"', text))
    missing = [p for p in pages if p.pid not in existing_ids]
    if not missing:
        return len(re.findall(r"<diagram\b", text)), 0
    close = data.rfind(b"</mxfile>")
    if close < 0:
        raise ValueError("现有图册缺少 </mxfile>：%s" % out)
    newline = b"\r\n" if b"\r\n" in data else b"\n"
    appended = b"".join(b"  " + p.xml().encode("utf-8") + newline for p in missing)
    merged = data[:close] + appended + data[close:]
    head_match = re.search(rb"<mxfile\b[^>]*>", merged)
    if not head_match:
        raise ValueError("现有图册缺少 mxfile 头：%s" % out)
    head = head_match.group(0)
    total = len(re.findall(rb"<diagram\b", merged))
    if re.search(rb'\bpages="\d+"', head):
        head = re.sub(rb'\bpages="\d+"', b'pages="%d"' % total, head, count=1)
    else:
        head = head[:-1] + b' pages="%d">' % total
    merged = merged[:head_match.start()] + head + merged[head_match.end():]
    out.write_bytes(merged)
    return total, len(missing)


def read_csv_rows(path):
    """把一个 CSV 读成字典列表；文件还没生成就返回空表（页面照出，不炸）。"""
    if not Path(path).is_file():
        return []
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def page_r6_verdict():
    """第 6 轮定音页：E120 vs S8-full 各 5 seed 的配对检验 + S8-open 幅度消融。

    这一页回答两件事：3 seed 挣到的 11% 是不是运气；把 0.25 的幅度上限
    放开到 1.0 会不会更好。表里的数字全部在渲染时直读 runs/r2_eval/ 的 CSV。
    """
    five = read_csv_rows(R2_EVAL / "s8_5seed.csv")
    tests = {r["weights"]: r for r in read_csv_rows(R2_EVAL / "s8_5seed_pertest.csv")}
    extra = {r["weights"]: r for r in read_csv_rows(R2_EVAL / "s8_5seed_extra.csv")}
    abla = read_csv_rows(R2_EVAL / "s8_ablation.csv")
    open_stats = read_csv_rows(R2_EVAL / "s8_open_stats.csv")

    def pick(rows, group, kind):
        return [float(r["nme"]) for r in rows
                if r.get("group") == group and r.get("weights") == kind and r.get("nme")]

    def mean(vals):
        return sum(vals) / len(vals) if vals else float("nan")

    def by_seed(group, kind):
        """{seed: NME}，只取跑完并有成绩的行。"""
        return {int(r["seed"]): float(r["nme"]) for r in five
                if r["group"] == group and r["weights"] == kind and r.get("nme")}

    def lower_count(kind):
        """S8-full 比 E120 更低的 seed 个数。"""
        e, s = by_seed("E120", kind), by_seed("S8-full", kind)
        return sum(1 for k in e if k in s and s[k] < e[k])

    def f6(x):
        return "%.6f" % x if x == x else "—"

    seed_rows = []
    all_seeds = sorted({int(r["seed"]) for r in five}) or [0, 1, 2, 3, 4]
    for seed in all_seeds:
        cells = ["s%d" % seed]
        for kind in ("best", "last"):
            e, s = by_seed("E120", kind), by_seed("S8-full", kind)
            if seed in e and seed in s:
                delta = (s[seed] - e[seed]) / e[seed] * 100
                cells += [f6(e[seed]), f6(s[seed]), "%.2f%%" % delta]
            else:
                cells += ["—", "—", "—"]
        seed_rows.append(cells)

    p = Page("m2p09", "02-第6轮定音-5seed配对与幅度消融", w_full=1260, gap_y=28)
    p.title("02 第 6 轮收官：5 个 seed 的配对对比 + 放开门控幅度的消融",
            "对应文档 docs/02-模型缝合篇 三.14｜E120 与 S8-full 各补 2 个 seed（s3/s4），S8-open 另跑 3 seed，"
            "全部 120 轮跑满、89 张换人测试集")

    if tests:
        lines = []
        for kind in ("best", "last"):
            row = tests.get(kind)
            if not row:
                continue
            ex = extra.get(kind, {})
            lines.append(("l", "%s：E120 %s → S8-full %s，均值变化 <b>%s</b>，逐 seed %d/%d 更低；"
                               "配对 t 检验 p=%s，Wilcoxon p=%s；逐图 %s : %s。"
                          % (kind, f6(float(row["e120_mean"])), f6(float(row["s8_mean"])),
                             "%.2f%%" % float(row["delta_pct_mean"]), lower_count(kind), len(by_seed("E120", kind)),
                             "%.4f" % float(row["t_p"]), "%.4f" % float(row["wilcoxon_p"]),
                             ex.get("wins_s8", "?"), ex.get("losses_s8", "?"))))
        p.full("一句话结论", lines, "green")
    else:
        p.full("一句话结论", [("l", "5 seed 数据还没跑完（runs/r2_eval/s8_5seed_pertest.csv 未生成）。")], "red")

    if seed_rows:
        p.full("逐 seed 配对明细（同一个 seed 两行的 best/last 直接可比）", [
            ("t", ["seed", "E120 best", "S8-full best", "best 变化",
                   "E120 last", "S8-full last", "last 变化"], seed_rows),
        ], "plain")

    five_seed_rows = []
    for kind in ("best", "last"):
        row = tests.get(kind)
        if not row:
            continue
        ex = extra.get(kind, {})
        five_seed_rows.append([
            kind,
            f6(float(row["e120_mean"])),
            f6(float(row["s8_mean"])),
            "!%.2f%%" % float(row["delta_pct_mean"]) if float(row["delta_pct_mean"]) < 0
            else "?%.2f%%" % float(row["delta_pct_mean"]),
            "%d / %d" % (lower_count(kind), len(by_seed("E120", kind))),
            "%.4f" % float(row["t_p"]),
            "%.4f" % float(row["wilcoxon_p"]),
            "%s : %s（%.2f%%）" % (ex.get("wins_s8", "?"), ex.get("losses_s8", "?"),
                                   float(ex.get("win_rate_pct", 0.0))),
        ])
    if five_seed_rows:
        p.full("5-seed 聚合与配对检验", [
            ("t", ["权重", "E120 均值（5 seed）", "S8-full 均值（5 seed）", "均值变化",
                   "逐 seed 更低", "配对 t p", "Wilcoxon p", "逐图胜率（445 张）"], five_seed_rows),
            ("l", "5 个样本时 Wilcoxon 的最小可能 p 就是 0.0625：p 贴着这个数说明每一对都同向，"
                  "不是「检验不显著」。"),
        ], "plain")

    if (R2_EVAL / "s8_5seed.csv").is_file():
        p.image(FIG_DIR / "s8-5seed.png",
                "5 个 seed 的配对连线：同一个 seed 的两个点连起来向下 = S8-full 更好", w=1260)

    abla_rows = []
    means = {}
    for group in ("E120", "S8-full", "S8-open"):
        for kind in ("best", "last"):
            vals = pick(abla, group, kind)
            if vals:
                means[(group, kind)] = mean(vals)
    e120_best = means.get(("E120", "best"), float("nan"))
    full_best = means.get(("S8-full", "best"), float("nan"))
    for group in ("E120", "S8-full", "S8-open"):
        b, l = means.get((group, "best")), means.get((group, "last"))
        if b is None and l is None:
            continue
        cells = [group, f6(b) if b is not None else "—", f6(l) if l is not None else "—"]
        if group == "E120":
            cells += ["—", "—"]
        else:
            d120 = (b - e120_best) / e120_best * 100 if b is not None else float("nan")
            cells.append(("!" if d120 < 0 else "?") + "%.2f%%" % d120)
            if group == "S8-full":
                cells.append("—")
            else:
                dfull = (b - full_best) / full_best * 100 if b is not None else float("nan")
                cells.append(("!" if dfull < 0 else "?") + "%.2f%%" % dfull)
        abla_rows.append(cells)
    if abla_rows:
        p.full("门控幅度消融：S8-open（幅度上限 0.25 → 1.0，alpha 初值 0.1 → 0.25）", [
            ("t", ["组", "best 均值（3 seed）", "last 均值（3 seed）",
                   "相对 E120（best）", "相对 S8-full（best）"], abla_rows),
        ], "plain")

    if open_stats:
        rows = []
        for row in open_stats:
            rows.append([
                "s%s" % row.get("seed", "?"),
                "层%s" % row.get("layer", "?"),
                "%.6f" % float(row["scale_mean"]) if row.get("scale_mean") else "—",
                ("%.4f ~ %.4f" % (float(row["scale_min"]), float(row["scale_max"])))
                if row.get("scale_min") and row.get("scale_max") else "—",
                "%.4f" % float(row["tanh_alpha_mean"]) if row.get("tanh_alpha_mean") else "—",
                ("%.4f ~ %.4f" % (float(row["tanh_alpha_min"]), float(row["tanh_alpha_max"])))
                if row.get("tanh_alpha_min") and row.get("tanh_alpha_max") else "—",
            ])
        p.full("S8-open 的 scale 实际范围（89 张测试图）", [
            ("t", ["seed", "层", "scale 均值", "scale 范围", "tanh(alpha) 均值", "tanh(alpha) 范围"], rows),
            ("l", "对照：S8-full 的 scale 只有 0.972~1.017（±2.7%）——放开上限后模型真把幅度用起来了吗，看这张表。"),
        ], "plain")

    return p


def build_all(out_dir):
    """两个方向各一个文件。用户要求：方向一一个，方向二一个。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 第 6 轮按逻辑重排（用户/架构师反馈：新页不许夹在旧页中间）。
    # 顺序 = 总览 → 基准与流程 → 数据 → 纪律 → 后半段的实验与发现 → 候选清单。
    dir1_pages = [page_overview(),                 # 00 总览
                  page_baseline(),                 # 基准线
                  page_pipeline(),                 # 怎么训练/推理/评测
                  page_base_result(),              # 基准实测（三代各 3 seed）
                  page_split(),                    # 切分与关键点编号
                  page_datasets(),                 # 七套数据集
                  page_datasets2(),                # 数据集的分布与校验
                  page_fusion(),                   # 生成深度：融合与纯生成
                  page_probe(),                    # 深度探针：这张图其实是桌面高度图
                  page_discipline(),               # 穷举纪律与判据
                  page_e120(),                     # 关掉早停：波动塌了 16 倍
                  page_e120_last(),                # E120 的 best 与 last
                  page_e120_c5(),                  # E120 重跑 C5
                  page_k3(),                       # K3 误差拆解
                  page_rgbhsv(),                   # RGB-only 色彩增强
                  page_cross(),                    # 交叉评测
                  page_soup(),                     # 权重平均
                  page_candidates()]               # 候选清单与进度
    # 顺序 = 总览 → 历史墙与清单 → 手术插入点 → S5/S6 → S7 → S8 原理图 → S8 成绩 → S8 消融归因。
    dir2_pages = [page_model_overview(),           # 00 总览
                  page_model(),                    # 第一轮撞的墙与候选清单
                  page_surgery_site(),             # 手术插在哪
                  page_s5_s6(),                    # S5 是对照，S6 才是改动
                  page_s7_probe(),                 # S5/S6 门控终值与 S7 架构探测
                  page_s7_result(),                # S7 跑完了
                  page_s8_arch(),                  # S8 网络结构原理图（第 6 轮新增）
                  page_s8_result(),                # S8 成绩
                  page_s8_ablation(),              # S8 消融归因
                  page_r6_verdict(),               # 第 6 轮定音：5 seed 配对 + 幅度消融
                  page_paper_material(),           # 第 7 轮：论文素材（图 + FPS）
                  page_r10_backbone(),             # 第 10 轮：跨骨干复验
                  page_r11_r13(),                  # 第 11+13 轮：几何约束与半监督
                  page_r12_r14(),                  # 第 12+14 轮：手心静音与空洞压测
                  page_p03_global()]               # P03：固定权重深度干预

    result = []
    for name, pages in (("01-数据集.drawio", dir1_pages), ("02-模型缝合.drawio", dir2_pages)):
        out = out_dir / name
        merge_existing_drawio(out, pages)
        result.append((out, pages))
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(Path(DEFAULT_OUT).parent))
    args = ap.parse_args()
    for out, pages in build_all(args.out_dir):
        actual_pages = len(re.findall(r"<diagram\b", out.read_text(encoding="utf-8")))
        print("已生成：%s" % out)
        print("  页数：%d（已有页原样保留，只追加缺失页；本次生成页定义 %d）  大小：%d 字节"
              % (actual_pages, len(pages), out.stat().st_size))
        for p in pages:
            print("    %-24s 右边界 %4d  底边 %4d" % (p.name, p.right, p.bottom))


if __name__ == "__main__":
    main()
