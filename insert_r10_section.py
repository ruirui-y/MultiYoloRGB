"""把 make_r10_section.py 生成的正文插进 docs/02-模型缝合篇.md（保持 CRLF）。

规则：
  - 目标位置 = "## 四、结论" 之前；
  - 已经存在 "### 16. " 小节时，先把它整段替换掉（可重复运行）；
  - 全文按原换行风格写回（本项目 md 是 CRLF），不引入 BOM。

用法：
    .venv\\Scripts\\python.exe insert_r10_section.py [--check]
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
DOC = REPO / "docs" / "02-模型缝合篇.md"
SECTION = REPO / "runs" / "r2_eval" / "r10_section.md"
MARKER = "## 四、结论"
HEAD = "### 16. "


def main() -> None:
    check = "--check" in sys.argv
    text = DOC.read_text(encoding="utf-8", newline="")
    section = SECTION.read_text(encoding="utf-8", newline="").replace("\r\n", "\n").rstrip("\n")

    if MARKER not in text:
        raise SystemExit(f"找不到锚点：{MARKER}")
    head_idx = text.index(MARKER)

    old_start = text.find(HEAD)
    if old_start != -1 and old_start < head_idx:
        removed = head_idx - old_start
        text = text[:old_start] + text[head_idx:]
        print(f"[覆盖] 旧的三.16 小节已移除（{removed} 字符）")
    else:
        print("[新增] 文档里还没有三.16")

    head_idx = text.index(MARKER)
    body = section.replace("\n", "\r\n") + "\r\n\r\n"
    new_text = text[:head_idx] + body + text[head_idx:]

    if check:
        print(f"[--check] 只预演，不落盘：将插入 {len(body)} 字符")
        return
    DOC.write_text(new_text, encoding="utf-8", newline="")
    lines = new_text.count("\r\n") + 1
    bare_lf = new_text.count("\n") - new_text.count("\r\n")
    print(f"写入 {DOC}  {DOC.stat().st_size} B / {lines} 行 / 裸 LF {bare_lf}")


if __name__ == "__main__":
    main()
