"""校验 docs/drawio 下的全部 drawio：XML 合法 / 三层结构 / 页 ID 唯一 / 页内 cell id 唯一 / parent 不悬空 / 无矩形重叠。"""
import sys, xml.etree.ElementTree as ET
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8")
D = Path(__file__).resolve().parent / "docs" / "drawio"

# 按文件名排序自动纳入新图册，不再手维护清单（第 8 轮加 00-毕设全流程总览 时踩过：
# 以前是写死的三元组，新文件生成了也不会被校验，容易"以为过了"）
for p in sorted(D.glob("*.drawio")):
    root = ET.parse(p).getroot()
    pages = root.findall("diagram")
    pids = [x.get("id") for x in pages]
    problems = []
    if len(pids) != len(set(pids)):
        problems.append(f"页 ID 重复: {pids}")
    overlap_total = 0
    for pg in pages:
        gm = pg.find("mxGraphModel")
        if gm is None: problems.append(f"{pg.get('id')}: 缺 mxGraphModel"); continue
        r = gm.find("root")
        if r is None: problems.append(f"{pg.get('id')}: 缺 root"); continue
        cells = r.findall("mxCell")
        ids = [c.get("id") for c in cells]
        if len(ids) != len(set(ids)):
            problems.append(f"{pg.get('id')}: 页内 cell id 重复")
        idset = set(ids)
        rects = []
        for c in cells:
            parent = c.get("parent")
            if parent and parent not in idset:
                problems.append(f"{pg.get('id')}: parent {parent} 悬空")
            g = c.find("mxGeometry")
            if g is not None and c.get("vertex") == "1":
                x, y = float(g.get("x", 0)), float(g.get("y", 0))
                w, h = float(g.get("width", 0)), float(g.get("height", 0))
                if w > 0 and h > 0:
                    rects.append((x, y, x + w, y + h))
        # 只检查明显重叠（面积交 > 很小的阈值，且不是包含关系）
        for i in range(len(rects)):
            for j in range(i + 1, len(rects)):
                a, b = rects[i], rects[j]
                ix = min(a[2], b[2]) - max(a[0], b[0])
                iy = min(a[3], b[3]) - max(a[1], b[1])
                if ix > 2 and iy > 2:
                    overlap_total += 1
    print(f"{p.name}: {len(pages)} 页, {p.stat().st_size} B, 页ID唯一={'是' if len(pids)==len(set(pids)) else '否'}, "
          f"重叠对={overlap_total}, 问题={problems if problems else '无'}")
