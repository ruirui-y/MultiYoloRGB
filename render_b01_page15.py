#!/usr/bin/env python3
"""只更新 docs/drawio/02-模型缝合.drawio 的第 15 页（B01 第五路来源对照）。

脚本读取 runs/b01/summary/{groups,pairs}.csv 生成结果卡片、配对判定和结论，
只替换第 15 页的 XML；其余页面按原始字节保留。第 15 页原有手工节点和边不动，
本脚本生成的节点 id 统一用 b01r_ 前缀，重复运行先删旧生成节点再重画。
"""
from __future__ import annotations

import argparse
import csv
import xml.etree.ElementTree as ET
from pathlib import Path


ROOT = Path(__file__).resolve().parent
DEFAULT_DRAWIO = ROOT / "docs" / "drawio" / "02-模型缝合.drawio"
DEFAULT_SUMMARY = ROOT / "runs" / "b01" / "summary"

PAGE_ID = "qjz19kdl-zn9t"
PAGE_NAME = "15-B01第五路来源对照"
ADDED_PREFIX = "b01r_"
PAIRS = (("D", "B"), ("C", "B"), ("B", "A"), ("D", "A"))
GROUP_LABELS = {
    "A": "A｜第五路关闭（nogen）",
    "B": "B｜第五路实采（带洞）",
    "C": "C｜第五路纯生成",
    "D": "D｜第五路融合",
}

CARD_STYLE = (
    "rounded=1;whiteSpace=wrap;html=1;fillColor=#dae8fc;"
    "strokeColor=#6c8ebf;fontSize=14;"
)
PAIR_STYLE = (
    "rounded=1;whiteSpace=wrap;html=1;fillColor=#f5f5f5;"
    "strokeColor=#666666;fontSize=13;"
)
VERDICT_STYLE = (
    "rounded=1;whiteSpace=wrap;html=1;fillColor=#f8cecc;"
    "strokeColor=#b85450;fontSize=18;fontStyle=1;"
)
TEXT_STYLE = (
    "text;html=1;align=left;verticalAlign=middle;"
    "fontSize=14;fontStyle=1;whiteSpace=wrap;"
)
NOTE_STYLE = (
    "text;html=1;align=left;verticalAlign=middle;"
    "fontSize=13;whiteSpace=wrap;"
)
FOOTER_STYLE = (
    "text;html=1;align=left;verticalAlign=middle;"
    "fontSize=12;fontColor=#666666;whiteSpace=wrap;"
)


def read_rows(path: Path) -> list[dict[str, str]]:
    """读 CSV，兼容 UTF-8 BOM。"""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def fmt_num(value: str) -> str:
    return f"{float(value):.6f}"


def fmt_delta(value: str) -> str:
    return f"{float(value):+.2f}%"


def load_summary(summary_dir: Path) -> tuple[dict, dict]:
    """读汇总并核对本页文案依赖的前提。"""
    groups: dict[str, dict[str, dict[str, str]]] = {}
    for row in read_rows(summary_dir / "groups.csv"):
        groups.setdefault(row["group"], {})[row["kind"]] = row

    for name in GROUP_LABELS:
        for kind in ("best", "last"):
            row = groups[name][kind]
            if (row["hits"], row["total"], row["valid_points"]) != ("90", "90", "630"):
                raise ValueError(f"{name}/{kind} 命中口径不符：{row}")

    pair_rows: dict[tuple[str, str, str], dict[str, str]] = {}
    for row in read_rows(summary_dir / "pairs.csv"):
        pair_rows[(row["group"], row["reference"], row["kind"])] = row
    for group, reference in PAIRS:
        for kind in ("best", "last"):
            row = pair_rows[(group, reference, kind)]
            if row["passed"].strip().lower() != "false":
                raise ValueError(f"{group} vs {reference} {kind} 已非未通过：{row}")

    return groups, pair_rows


def add_box(
    root: ET.Element,
    cell_id: str,
    value: str,
    style: str,
    x: int,
    y: int,
    width: int,
    height: int,
) -> None:
    cell = ET.SubElement(
        root,
        "mxCell",
        {
            "id": cell_id,
            "parent": "1",
            "style": style,
            "value": value,
            "vertex": "1",
        },
    )
    ET.SubElement(
        cell,
        "mxGeometry",
        {
            "x": str(x),
            "y": str(y),
            "width": str(width),
            "height": str(height),
            "as": "geometry",
        },
    )


def build_added_cells(groups: dict, pair_rows: dict) -> list[ET.Element]:
    """按当前 CSV 生成第 15 页下半部分的结果节点。"""
    holder = ET.Element("holder")
    heading = (
        "结果｜hand_r2 验证集（30 张 × 7 点）· 每组 3 seed · "
        "四组均 90/90 命中、630 有效点\n"
        "数值为 NME 均值（样本标准差见 Markdown）· NME 越低越好"
    )
    add_box(holder, "b01r_heading", heading, TEXT_STYLE, 60, 795, 1180, 42)

    for index, (name, label) in enumerate(GROUP_LABELS.items()):
        row = groups[name]
        value = (
            f"{label}\n"
            f"best {fmt_num(row['best']['mean'])}｜last {fmt_num(row['last']['mean'])}"
        )
        add_box(
            holder,
            f"b01r_card_{name}",
            value,
            CARD_STYLE,
            60 + index * 310,
            850,
            280,
            130,
        )

    add_box(
        holder,
        "b01r_pairs_heading",
        "预设配对（同 seed；best / last 分开；delta < 0 表示该组比参照好）",
        TEXT_STYLE,
        60,
        1000,
        1180,
        28,
    )
    for index, (group, reference) in enumerate(PAIRS):
        best = pair_rows[(group, reference, "best")]
        last = pair_rows[(group, reference, "last")]
        value = (
            f"{group} 对 {reference}｜best {fmt_delta(best['delta_pct'])}"
            f"（{best['wins']}/3 胜） · last {fmt_delta(last['delta_pct'])}"
            f"（{last['wins']}/3 胜）\n未过门槛"
        )
        add_box(
            holder,
            f"b01r_pair_{group}_{reference}",
            value,
            PAIR_STYLE,
            60 + (index % 2) * 600,
            1040 + (index // 2) * 82,
            580,
            66,
        )

    add_box(
        holder,
        "b01r_verdict",
        "8 项预设配对全部未过门槛（0/8）\n未证明哪种第五路来源有效",
        VERDICT_STYLE,
        60,
        1210,
        1180,
        78,
    )
    add_box(
        holder,
        "b01r_threshold",
        "门槛：三 seed 全胜 · 均值至少低 10% · 样本标准差不增加",
        NOTE_STYLE,
        60,
        1298,
        1180,
        24,
    )
    add_box(
        holder,
        "b01r_footer",
        "B/C：训练收尾验证异常，权重已独立评测。",
        FOOTER_STYLE,
        60,
        1330,
        1180,
        22,
    )
    return list(holder)


def split_pages(xml_text: str) -> tuple[str, list[str], str]:
    """把 mxfile 文本拆成前导、各页面原始片段、尾随，页片段保持原字节。"""
    start = xml_text.index("<mxfile")
    first_diagram = xml_text.index("<diagram", start)
    prefix = xml_text[:first_diagram]
    pages: list[str] = []
    position = first_diagram
    while True:
        next_start = xml_text.find("<diagram", position)
        if next_start < 0:
            break
        end = xml_text.index("</diagram>", next_start) + len("</diagram>")
        pages.append(xml_text[next_start:end])
        position = end
    suffix = xml_text[position:]
    return prefix, pages, suffix


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--drawio", type=Path, default=DEFAULT_DRAWIO)
    parser.add_argument("--summary", type=Path, default=DEFAULT_SUMMARY)
    args = parser.parse_args()

    groups, pair_rows = load_summary(args.summary)
    xml_text = args.drawio.read_text(encoding="utf-8")
    prefix, page_texts, suffix = split_pages(xml_text)
    if len(page_texts) != 15:
        raise SystemExit(f"期望 15 页，实际 {len(page_texts)} 页")

    page = ET.fromstring(page_texts[14])
    if page.get("id") != PAGE_ID or page.get("name") != PAGE_NAME:
        raise SystemExit("第 15 页不是 B01 页面，停止")

    root = page.find("mxGraphModel/root")
    if root is None:
        raise SystemExit("第 15 页缺少 mxGraphModel/root")
    for cell in list(root):
        if (cell.get("id") or "").startswith(ADDED_PREFIX):
            root.remove(cell)
    for cell in build_added_cells(groups, pair_rows):
        root.append(cell)

    model = page.find("mxGraphModel")
    if model is not None:
        model.set("pageWidth", "1300")
        model.set("pageHeight", "1400")

    new_page_text = ET.tostring(page, encoding="unicode")
    new_xml_text = prefix + "\n  ".join(
        page_texts[:14] + [new_page_text]
    ) + suffix

    # 写回前确认第 1–14 页逐字节未变。
    new_prefix, new_pages, _ = split_pages(new_xml_text)
    if new_prefix != prefix or new_pages[:14] != page_texts[:14]:
        raise SystemExit("内部检查失败：其它页面发生了变化")

    args.drawio.write_text(new_xml_text, encoding="utf-8")
    print(f"已更新：{args.drawio}")
    print(f"页面：{len(new_pages)}  第 15 页：{PAGE_NAME} ({PAGE_ID})")


if __name__ == "__main__":
    main()
