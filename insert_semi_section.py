r"""把 §三.19（半监督）插进 docs/02-模型缝合篇.md，并在「对下一步的意义」末尾补第 6 条。

插在 `## 四、结论` 之前；保持 CRLF（文件原本是 CRLF，用 newline="" 读写不转换）。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(r"H:\YJJ\Yolo_RGBD\MultiYoloRGB")
DOC = REPO / "docs" / "02-模型缝合篇.md"
SEC = REPO / "runs" / "r2_eval" / "semi_sec19.md"

BULLET6 = """6. **第 13 轮把「补数据」这条路也量了一遍：伪标签没有帮助**。用 5 颗 S8 教师给 315 帧右手无标注帧打伪标签、
   189 帧入选（5 教师框共识 100%、σ_nme ≤ 0.01242），补进训练集后 E120 与 S8 两组都没变好
   （S8_Semi best 比原 S8-full 差 6.32%，逐图只赢 31.84%，p<1e-6；E120_Semi 差 2.12%，
   而且误差只是从 K0/K2/K6 搬到了 K3/K1/K5）。所以「数据不够就补无标注帧」在当前配方下不成立，
   下一步要么改伪标签的用法（置信度加权 / EMA 自训练 / 一致性正则），要么回到方向 2 的结构侧。出处：三.19
"""


def main() -> None:
    with DOC.open(encoding="utf-8", newline="") as fh:
        text = fh.read()
    with SEC.open(encoding="utf-8", newline="") as fh:
        section = fh.read()

    if "三.19" in text:
        raise SystemExit("文档里已经有三.19，先手工确认再跑")

    lines = text.split("\r\n") if "\r\n" in text else text.split("\n")
    crlf = "\r\n" in text

    idx = next(i for i, l in enumerate(lines) if l.strip() == "## 四、结论")
    section_lines = [l.rstrip("\r") for l in section.splitlines()]
    new_lines = lines[:idx] + section_lines + [""] + lines[idx:]

    # 「对下一步的意义」最后一条之后补第 6 条
    tail_start = next(i for i, l in enumerate(new_lines) if l.strip() == "### 对下一步的意义")
    insert_at = len(new_lines)
    for i in range(tail_start + 1, len(new_lines)):
        if new_lines[i].startswith("## ") or new_lines[i].startswith("### "):
            insert_at = i
            break
    while insert_at > tail_start and not new_lines[insert_at - 1].strip():
        insert_at -= 1
    new_lines = new_lines[:insert_at] + BULLET6.rstrip("\n").split("\n") + [""] + new_lines[insert_at:]

    out = ("\r\n" if crlf else "\n").join(new_lines)
    with DOC.open("w", encoding="utf-8", newline="") as fh:
        fh.write(out)

    total = len(new_lines)
    print(f"已写入 {DOC}")
    print(f"总行数 {len(lines)} → {total}（插入 §三.19 {len(section_lines)} 行 + 「对下一步的意义」第 6 条）")
    print(f"三.19 出现在第 {next(i for i, l in enumerate(new_lines) if '三.19' in l) + 1} 行；"
          f"四、结论 在第 {next(i for i, l in enumerate(new_lines) if l.strip() == '## 四、结论') + 1} 行")


if __name__ == "__main__":
    main()
