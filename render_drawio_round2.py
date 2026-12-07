# -*- coding: utf-8 -*-
"""把第二轮文档（docs/00 起）翻译成 drawio。

md 给 AI（报错原文、路径、命令），drawio 给人（结构、流向、对照）。
这个脚本只做翻译：内容全部来自 docs/00-约定与基准线.md，不新增数字。

产出：yolov8_rgbd_detection/YJJ_DrawIo/04-第二轮-26基准线.drawio（多页，一页一阶段）

用法：
    .venv/Scripts/python.exe render_drawio_round2.py
    .venv/Scripts/python.exe render_drawio_round2.py --out 其它路径.drawio
"""
import argparse
import math
from pathlib import Path
from xml.sax.saxutils import escape

REPO = Path(__file__).resolve().parent
DEFAULT_OUT = (REPO.parent / "yolov8_rgbd_detection" / "YJJ_DrawIo"
               / "04-第二轮-26基准线.drawio")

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


def table_html(headers, rows):
    parts = ['<table border="1" cellspacing="0" cellpadding="4" '
             'style="border-collapse:collapse;font-size:10px">']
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

    def __init__(self, pid, name):
        self.pid = pid
        self.name = name
        self.cells = []
        self.y = MARGIN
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
        self.add(MARGIN, self.y, W_FULL, 32, "<b>" + text + "</b>",
                 "text;html=1;fontSize=17;align=left;verticalAlign=middle;")
        self.y += 34
        if sub:
            self.add(MARGIN, self.y, W_FULL, 18, sub,
                     "text;html=1;fontSize=10;fontColor=#666666;align=left;verticalAlign=middle;")
            self.y += 22
        self.y += 6

    def block(self, heading, items, w=W_FULL, x=MARGIN, color="plain", fs=11):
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
        bw = (W_FULL - GAP_X * (n - 1)) // n
        y0 = self.y
        tallest = 0
        x = MARGIN
        for b in blocks:
            h = self.block(b["title"], b["items"], w=bw, x=x,
                           color=b.get("color", color), fs=b.get("fs", 11))
            tallest = max(tallest, h)
            x += bw + GAP_X
        self.y = y0 + tallest + GAP_Y

    def full(self, heading, items, color="plain", fs=11):
        self.y += self.block(heading, items, color=color, fs=fs) + GAP_Y

    def ascii(self, text):
        h = 14 + text.count("\n") * 15 + 12
        self.add(MARGIN, self.y, W_FULL, h,
                 escape(text),
                 "text;html=0;fontSize=12;fontFamily=Consolas;align=left;"
                 "verticalAlign=top;whiteSpace=wrap;")
        self.y += h + GAP_Y

    def xml(self):
        height = max(900, self.bottom + 60)
        return ('<diagram id="%s" name="%s"><mxGraphModel dx="1400" dy="900" grid="1" '
                'gridSize="10" guides="1" tooltips="1" connect="1" arrows="1" fold="1" '
                'page="1" pageScale="1" pageWidth="880" pageHeight="%d" math="0" shadow="0">'
                '<root><mxCell id="0"/><mxCell id="1" parent="0"/>%s</root></mxGraphModel></diagram>'
                % (self.pid, escape(self.name, {'"': "&quot;"}), height, "".join(self.cells)))


# ------------------------------------------------------------------ 第 1 页
def page_overview():
    p = Page("r2p00", "00 第二轮怎么走")
    p.title("00 第二轮 · 推倒重来，只为一件事：论文能过",
            "对应文档 docs/00-约定与基准线.md｜判据是有对照、多 seed、每个数字能指回 CSV，不是 SOTA")

    p.full("老师的两条判词，决定了全部工作方向", [
        ("t", ["判词", "翻成人话", "归到哪个方向"],
         [["模型是原生的，没有创新点", "光换输入不够，得动 YOLO 本身", "方向 2：改模型结构"],
          ["生成深度证明不了有效", "别用生成深度「替代」相机，要「取长补短」", "方向 1：融合进数据"]]),
    ], "blue")

    p.ascii(
        "第一轮（2026-09 ~ 2026-12）\n"
        "   手背 / 腹部 / 手心 三个部位，8 个数据集变体，几十组训练\n"
        "   三个硬伤：单 seed 下结论、口径来回变、没有统一基准\n"
        "        │\n"
        "        ▼\n"
        "第二轮（2026-12 起）  推倒重来\n"
        "   基准钉死 ──▶ 穷举「数据集」方向 ──▶ 全部验完才动「模型结构」\n"
        "        │              │                        │\n"
        "        │              │                        └─ 方向 2（未开始）\n"
        "        │              └─ D1 编码精度 / D2 扩数据 / D3 深度增强 / D4 五通道\n"
        "        └─ filtered 数据集 + 只跑 26 + 3 seed + <10% 当噪声")

    p.full("「取长补短」的正确定义 —— 我曾经理解反过一次", [
        ("l", "<b>深度相机的长处</b>：每像素有绝对毫米尺度"),
        ("l", "<b>生成网络的长处</b>：形状对、没有洞"),
        ("l", "两者合起来 = 一张<b>有绝对尺度、无洞</b>的深度图 ← 这才是目标"),
        ("l", "<b>替代</b>（用生成换掉真实）不是目标，替代成功只是融合的副产品"),
        ("l", "我已经证明过替代不行：相关系数 0.8924、逐像素标准差 90mm、有符号偏差 −0.00（误差随机，修不掉）"),
    ], "green")
    return p


# ------------------------------------------------------------------ 第 2 页
def page_baseline():
    p = Page("r2p01", "00 基准线")
    p.title("00 基准线 · 钉死，不许换",
            "对应文档 docs/00-约定与基准线.md 第二节")

    p.row([
        dict(title="基准是什么", color="blue", items=[
            ("l", "数据集　<b>hand</b>（filtered，洞 0.00%）"),
            ("l", "测试集　<b>hand_common</b> 100 张跨人"),
            ("l", "模型　　<b>yolo26n</b>"),
            ("l", "训练　　52 张 / 验证 11 张 / 120 轮 / patience 20"),
        ]),
        dict(title="成绩（NME 越小越好）", color="green", items=[
            ("l", "seed 0　<b>0.059238</b>　100/100"),
            ("l", "seed 1　0.057968　100/100"),
            ("l", "seed 2　0.053695　100/100"),
            ("l", "<b>3 seed 均值 0.056967 ± 0.002904</b>"),
        ]),
    ])

    p.full("为什么是 filtered，不是 raw", [
        ("l", "raw（洞 12.78%）是我 2026-12-03 为做对照临时造的，<b>不是原先的数据集</b>；原先的就是 hand（2026-09-11 建立）"),
        ("l", "filter_depth.py 是采集端原有的清洗脚本，这条数据集已经跑过 8 / 11 / 26 三代，不用重测就有统一起点"),
        ("t", ["模型", "第 4 通道 = 真实深度（filtered）", "第 4 通道 = 无（纯 RGB）"],
         [["v8", "0.067529", "0.081902"],
          ["11", "0.070292", "0.069164"],
          ["!26", "!0.059238", "0.079497"]]),
    ], "plain")

    p.full("为什么后面全用 26，代价是什么", [
        ("l", "<b>好处</b>：26 在三代里最好；只跑一个模型，算力是三代的三分之一，可以把穷举做深（一项候选 × 3 seed ≈ 12 分钟，三代要 36 分钟）"),
        ("l", "<b>代价</b>：第二轮所有结论只绑在 26 上。第一轮已经证明同一个深度改动三代的反应能差 40 个百分点，换模型未必成立"),
    ], "yellow")

    p.full("三代对同一深度改动的反应，差得有多离谱（第一轮实测）", [
        ("t", ["改动", "v8", "11", "26"],
         [["深度清零", "+11.93%", "?+53.01%", "+7.73%"],
          ["深度反转", "+6.25%", "−15.38%", "+4.81%"],
          ["填成常数", "+9.08%", "−12.45%", "+2.40%"],
          ["第 1 层输出 ×0.5", "+33.04%", "−14.89%", "+11.28%"]]),
        ("l", "同一个改动，11 降 15% 而 v8 涨 6% —— 所以「26 上的结论」不许外推到 8 / 11"),
    ], "grey")
    return p


# ------------------------------------------------------------------ 第 3 页
def page_discipline():
    p = Page("r2p02", "00 穷举纪律与判据")
    p.title("00 穷举纪律 · 没有这四条，穷举出来的数字全是噪声",
            "对应文档 docs/00-约定与基准线.md 第三节、第五节判据")

    p.full("四条纪律", [
        ("l", "<b>① 先量噪声地板，&lt;10% 当噪声</b>　同数据集只换 seed，26 在 0.0516 ~ 0.0623 之间跳（跨度 20%）"),
        ("l", "<b>② 单 seed 不许下结论</b>　反例：融合首跑 0.051640（当时写「提升 12.8%」）→ 3 seed 0.058164（真实 +2.1%，反而略差）"),
        ("l", "<b>③ 一次只动一个变量</b>　反例：第一版融合同时改「洞外用哪份值」和「洞里怎么填」，跑出 0.066029 分不清归因"),
        ("l", "<b>④ 每个数字必须指回 CSV</b>　汇报成绩时同时给 runs/.../&lt;条件&gt;/summary.csv"),
    ], "red")

    p.full("通过线（事先定好，不许事后改）", [
        ("t", ["项", "通过线"],
         [["命中数", "100/100，掉一张就没有可比性"],
          ["!3 seed 均值", "!≤ 0.051270（比基准 0.056967 低 ≥ 10%）才算变好"],
          ["标准差", "≤ 0.005808（基准 0.002904 的 2 倍），超了就是「均值略好、方差变大」，不可用"],
          ["可复现", "能给出 runs/ 下的 CSV 路径"],
          ["数字一致", "verify_doc_numbers.py 查得到或算术复核得对"]]),
    ], "green")

    p.full("第一轮哪些结论还能引用，哪些不能", [
        ("t", ["能不能", "说法", "为什么"],
         [["!能", "!26 在手背 filtered 上最好", "!三代同数据集同口径"],
          ["!能", "!洞区饱和和定位精度是两件事", "!五种补洞：饱和 36.9%→3.9%，NME 反而 +2.1%"],
          ["!能", "!4 通道的收益与深度内容基本无关", "!手心第 4 层全零重训：0.159→0.132→0.135"],
          ["?不能", "?融合提升 12.8%", "?seed 0 一次，3 seed 后 +2.1%"],
          ["?不能", "?全图混合提升 17.5%", "?blend seed 1 一次，三 seed 均值 +6.8% 且方差 6 倍"],
          ["?不能", "?raw 不填洞差 6.9%", "?只有 1 个 seed，6.9% 在噪声内"],
          ["?不能", "?w=0.75 是最优权重", "?三权重不成单调，根本排不出名次"]]),
    ], "plain")
    return p


# ------------------------------------------------------------------ 第 4 页
def page_candidates():
    p = Page("r2p03", "00 方向1候选清单")
    p.title("00 方向 1 · 候选清单与进度",
            "对应文档 docs/00-约定与基准线.md 第五节｜每验完一项就把 ⬜ 改 ✅，补 mean ± std 和 CSV 路径")

    p.ascii(
        "✅ 已验完（第一轮 3 seed，作参考线，第二轮不重跑）\n"
        "   上游滤波（基准）              0.056967 ± 0.002904\n"
        "   融合：滤波当底、洞里换生成     0.058164 ± 0.005721    +2.1%\n"
        "   洞里填零 / 中位数 / inpaint    0.061496 / 0.062585 / 0.066042\n"
        "   全图加权混合 w=0.75            0.060825 ± 0.017558    +6.8%\n"
        "\n"
        "⬜ 待验（第二轮，按此顺序）\n"
        "   D1  深度编码精度    uint8 254 级 → 缩窄 clip 区间，1 个通道值 2.95mm → 1.5mm\n"
        "   D2  训练集扩充      当前只有 52 张，手背原始 1188 帧\n"
        "   D3  深度专用增强    现在的增强全是给 RGB 的，第 4 层只跟着翻转\n"
        "   D4  5 通道          RGB + 真实深度 + 生成深度，要改第一层")

    p.full("四项候选分别在赌什么", [
        ("t", ["编号", "赌的是什么", "如果对了会看到什么", "风险"],
         [["D1", "现在 1 个通道值 = 2.95mm，精度被量化卡住", "误差降到 1.5mm/值，NME 掉 ≥10%", "手背深度差中位 408mm，2.95mm 的空洞可能根本不是瓶颈"],
          ["D2", "52 张太少，模型没学够", "加数据后方差变小、均值下移", "扩充的数据跨人/跨光照，可能引入新分布"],
          ["D3", "第 4 层没吃到任何增强，等于只训了 RGB 的增强", "换一种增强后成绩稳定变好", "深度增强容易造出物理上不存在的深度关系"],
          ["D4", "真实 + 生成各走一路，模型自己决定信谁", "明显好于任一单路", "要改第一层，可能被算进「方向 2」——<b>做之前必须先问</b>"]]),
    ], "yellow")

    p.full("贯穿全程的一条边界", [
        ("l", "这一整套只在<b>手背 + 26</b>上成立。腹部、手心第一轮做完了，不再碰；v8、11 不再跑"),
        ("l", "想在方向 1 没走完时提前进方向 2，必须先问用户，不许自己跳"),
    ], "grey")
    return p


def build(out_path):
    pages = [page_overview(), page_baseline(), page_discipline(), page_candidates()]
    body = "".join(p.xml() for p in pages)
    xml = ('<mxfile host="app.diagrams.net" modified="2026-12-07T00:00:00.000Z" '
           'agent="render_drawio_round2.py" version="24.0.0" type="device">'
           + body + "</mxfile>")
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(xml, encoding="utf-8")
    return out, pages


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    args = ap.parse_args()
    out, pages = build(args.out)
    print("已生成：%s" % out)
    print("页数：%d" % len(pages))
    for p in pages:
        print("  %-22s 右边界 %4d  底边 %4d" % (p.name, p.right, p.bottom))


if __name__ == "__main__":
    main()
