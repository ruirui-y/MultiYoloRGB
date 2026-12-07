# -*- coding: utf-8 -*-
r"""交叉评测：把每个模型拿去跑「别人家」的测试集，看掉分是训练时造成的还是测试时造成的。

为什么要这一步：
    run_r2.py 里的比法是「每个模型在自己训练时那套深度编码上评测」，
    这是最公平的部署比法，但它分不清两件事 ——
      A. 拿改过的深度去训，训出来的模型更差（训练时的影响）
      B. 只是测试那一刻把深度改了，模型看不懂（测试时的影响）
    这一轮跑的就是 A/B 拆开：D0 的三个模型 × 四套候选的测试集。

    如果 D0 的模型放到 C1 测试集上也掉，说明掉分主要来自「模型没见过这种编码」；
    如果 D0 的模型在四套上几乎不变，说明掉分是训练时就被带偏了。

用法：
    .venv/Scripts/python.exe cross_eval_r2.py
    .venv/Scripts/python.exe cross_eval_r2.py --models base_26_s0 base_26_s1 --datasets C1 C3

输出：
    runs/r2_eval/cross/summary.csv       明细
    runs/r2_eval/cross/pivot.md          模型 × 数据集的 NME 表，直接贴进文档
"""
import argparse
import csv
import subprocess
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(r"H:\YJJ\Yolo_RGBD\MultiYoloRGB")
PY = REPO / ".venv" / "Scripts" / "python.exe"
DS_ROOT = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\datasets")
TRAIN_OUTPUT = (REPO.parent / "yolov8_rgbd_detection" / "runs" / "pose"
                / "runs" / "train_r2")
OUT = REPO / "runs" / "r2_eval" / "cross"

DATASETS = {
    "D0": "hand_r2",
    "C1": "hand_r2_filtered",
    "C3": "hand_r2_median",
    "C4": "hand_r2_inpaint",
    "D1": "hand_r2_d1",
    "C6": "hand_r2_gen",
    "C5": "hand_r2_fuse",
}

# 被评测的模型：D0 的 26 三个种子 + 各候选的 26 三个种子
DEFAULT_MODELS = (
    ["base_26_s%d" % s for s in (0, 1, 2)]
    + ["%s_26_s%d" % (c.lower(), s) for c in ("C1", "C3", "C4", "D1", "C6", "C5")
       for s in (0, 1, 2)]
)


def best_of(name):
    """训练产物里的 best.pt 路径。"""
    return TRAIN_OUTPUT / name / "weights" / "best.pt"


def run_one(model, code):
    """调 test_all.py 在某个数据集的 test split 上评测一个模型。"""
    weights = best_of(model)
    if not weights.is_file():
        return None, "没有 best.pt：%s" % weights
    out_dir = OUT / ("%s@%s" % (model, code))
    cmd = [
        str(PY), "test_all.py",
        "--dataset-root", str(DS_ROOT / DATASETS[code]),
        "--weights", str(weights),
        "--output-dir", str(out_dir),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO), capture_output=True,
                          text=True, encoding="utf-8", errors="replace")
    summary = out_dir / "summary.csv"
    if not summary.is_file():
        tail = (proc.stdout or "")[-400:]
        return None, "没有 summary.csv；输出尾部 %s" % tail.replace("\n", " ")
    with open(summary, encoding="utf-8-sig") as f:
        row = list(csv.DictReader(f))[0]
    return (float(row["nme"]), row.get("matched", ""), row.get("total", ""),
            row.get("avg_ms", "")), ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="要评测的模型名")
    ap.add_argument("--datasets", nargs="+", default=None, help="要用的数据集代号")
    ap.add_argument("--skip-existing", action="store_true",
                    help="已经评过的组合直接复用，只补缺的（加 C5/C6 时用，省一半时间）")
    args = ap.parse_args()

    models = args.models or DEFAULT_MODELS
    codes = args.datasets or list(DATASETS)

    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    total = len(models) * len(codes)
    done = 0
    print("交叉评测：%d 个模型 × %d 个测试集 = %d 次" % (len(models), len(codes), total))
    print("=" * 78)

    for model in models:
        for code in codes:
            done += 1
            # 已经评过的组合直接跳过，结果最后由下面「扫目录」统一汇总，
            # 所以跳过也不会丢行。
            old_summary = OUT / ("%s@%s" % (model, code)) / "summary.csv"
            if args.skip_existing and old_summary.is_file():
                print("[%2d/%2d] %-12s @ %-3s 已有，跳过" % (done, total, model, code),
                      flush=True)
                continue
            res, err = run_one(model, code)
            if res is None:
                print("[%2d/%2d] %-12s @ %-3s 失败 %s" % (done, total, model, code, err), flush=True)
                rows.append({"model": model, "test_on": code, "nme": "",
                             "matched": "", "total": "", "avg_ms": "", "error": err})
                continue
            nme, matched, tot, ms = res
            print("[%2d/%2d] %-12s @ %-3s NME %.6f  命中 %s/%s  %s ms"
                  % (done, total, model, code, nme, matched, tot, ms), flush=True)
            rows.append({"model": model, "test_on": code, "nme": "%.6f" % nme,
                         "matched": matched, "total": tot, "avg_ms": ms, "error": ""})

    # 汇总不靠 rows（本轮的），而是扫 OUT 下所有 <模型>@<测试集> 目录。
    # 这样分批跑、带 --skip-existing 跑，都不会把上一次的结果覆盖掉。
    rows = []
    for sub in sorted(OUT.iterdir()):
        if not sub.is_dir() or "@" not in sub.name:
            continue
        summary_file = sub / "summary.csv"
        if not summary_file.is_file():
            continue
        model, code = sub.name.split("@", 1)
        with open(summary_file, encoding="utf-8-sig") as handle:
            data = list(csv.DictReader(handle))
        if not data:
            continue
        row = data[0]
        try:
            nme_text = "%.6f" % float(row["nme"])
        except (KeyError, ValueError):
            continue
        rows.append({"model": model, "test_on": code, "nme": nme_text,
                     "matched": row.get("matched", ""), "total": row.get("total", ""),
                     "avg_ms": row.get("avg_ms", ""), "error": ""})

    csv_path = OUT / "summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "test_on", "nme", "matched",
                                          "total", "avg_ms", "error"])
        w.writeheader()
        w.writerows(rows)

    # 透视表：行=模型，列=测试集
    table = {}
    for r in rows:
        if r["nme"] == "":
            continue
        table.setdefault(r["model"], {})[r["test_on"]] = r["nme"]

    lines = ["| 模型 \\ 测试集 | " + " | ".join(codes) + " |",
             "|---" * (len(codes) + 1) + "|"]
    for model in models:
        if model not in table:
            continue
        cells = [table[model].get(c, "—") for c in codes]
        lines.append("| %s | %s |" % (model, " | ".join(cells)))
    md = "\n".join(lines) + "\n"
    (OUT / "pivot.md").write_text(md, encoding="utf-8")

    print()
    print(md)
    print("已写：%s" % csv_path)
    print("已写：%s" % (OUT / "pivot.md"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
