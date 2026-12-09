# -*- coding: utf-8 -*-
r"""深度信息量探针：手背这张深度图里，到底还剩多少"手 vs 桌面"的信息。

只在 hand_r2 的 test 前 60 帧上做一次只读统计，回答三个问题：

    ① 按 GT 框粗分"框内（手）/ 框外（桌面）"，两边第 4 通道的中位差多少毫米？
    ② 桌面自己（框外）的 5~95 分位跨度有多大？—— 比 ① 大还是小？
    ③ 同一帧里 7 个关键点之间的高度差有多大？

第 4 通道编码（见 hand_r2/README.md）：
    有效像素 ch4 = 1 + (clip(d, 1100, 1850) - 1100) * 254 / 750
    洞里写 0
所以反算毫米用 d = 1100 + (ch4 - 1) * 750 / 254（1 个通道值 = 2.95mm）。

为什么要有这个脚本：这三行数字以前写在 docs/01 里，来源是一次性探针
（`/tmp/probe_depth.py`，不进仓库），图册要引用就只能手抄。现在把它固化成
仓库里的脚本，统计结果落 runs/r2_eval/depth_info_probe.csv，
图册与文档都从 CSV 读数。

用法：
    .venv/Scripts/python.exe depth_info_probe.py
    .venv/Scripts/python.exe depth_info_probe.py --limit 60 --split test
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
DEFAULT_DATASET = REPO.parent / "Resource" / "hand_back" / "datasets" / "hand_r2"

SCALE = 750.0 / 254.0        # 一个通道值多少毫米
BASE_MM = 1100.0             # 通道值 1 对应的毫米数
KPT_COUNT = 7


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="深度信息量探针（只读统计）")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET))
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int, default=60, help="取前 N 帧（按文件名排序）")
    parser.add_argument("--output-dir", default=str(REPO / "runs" / "r2_eval"))
    parser.add_argument("--out-name", default="depth_info_probe.csv")
    return parser.parse_args()


def to_mm(channel_value: float) -> float:
    """通道值 → 毫米。洞（0）不参与统计，所以这里只处理 >= 1 的值。"""
    return BASE_MM + (channel_value - 1.0) * SCALE


def read_label(path: Path) -> tuple[tuple[float, float, float, float], np.ndarray]:
    """读一帧的 YOLO-pose 标签：返回归一化框 (cx,cy,w,h) 与 7 个关键点 (x,y,v)。"""
    values = [float(v) for v in path.read_text(encoding="utf-8").split()]
    box = tuple(values[1:5])
    rest = values[5:]
    keypoints = np.array(rest, dtype=float).reshape(-1, 3)[:KPT_COUNT]
    return box, keypoints


def hist_stats(hist: np.ndarray, percentile: float) -> float:
    """在"通道值直方图"上求分位数（不展开成像素数组，省内存）。"""
    total = hist.sum()
    target = total * percentile / 100.0
    cumulative = np.cumsum(hist)
    index = int(np.searchsorted(cumulative, target, side="left"))
    return float(min(max(index, 0), len(hist) - 1))


def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root) / "rgbd"
    images = sorted((root / "images" / args.split).glob("*.png"))[: args.limit]
    labels = root / "labels" / args.split
    if not images:
        raise SystemExit("没找到图片：%s" % (root / "images" / args.split))

    # 框内 / 框外各存一条 256 桶的通道值直方图（v=0 是洞，单独计数）
    hist_in = np.zeros(256, dtype=np.int64)
    hist_out = np.zeros(256, dtype=np.int64)
    holes_in = holes_out = 0
    kpt_mm: list[float] = []          # 全部关键点的毫米值（60×7）
    span_mm: list[float] = []         # 每一帧 7 点的"最高减最低"毫米差

    for image_path in images:
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None or image.ndim != 3 or image.shape[2] < 4:
            raise SystemExit("第 4 通道读不到：%s shape=%s" % (image_path.name, None if image is None else image.shape))
        depth = image[:, :, 3]
        height, width = depth.shape

        box, keypoints = read_label(labels / (image_path.stem + ".txt"))
        cx, cy, bw, bh = box
        # 框边界用截断而不是四舍五入：docs/01 里那组数字（框内中位 1593）就是截断口径，
        # 差 1 个通道值（约 3mm）在文档之间就会被看成"两处对不上"，所以这里固定成截断。
        x1 = int((cx - bw / 2) * width)
        x2 = int((cx + bw / 2) * width)
        y1 = int((cy - bh / 2) * height)
        y2 = int((cy + bh / 2) * height)
        x1, x2 = max(0, min(x1, width)), max(0, min(x2, width))
        y1, y2 = max(0, min(y1, height)), max(0, min(y2, height))

        inside = np.zeros_like(depth, dtype=bool)
        inside[y1:y2, x1:x2] = True

        values = depth.astype(np.int32)
        hole = values == 0
        valid = ~hole
        hist_in += np.bincount(values[valid & inside], minlength=256)
        hist_out += np.bincount(values[valid & ~inside], minlength=256)
        holes_in += int((hole & inside).sum())
        holes_out += int((hole & ~inside).sum())

        # 7 个关键点各自取它所在像素的深度值
        frame_values = []
        for kx, ky, visible in keypoints:
            if visible <= 0:
                continue
            px = int(round(kx * width))
            py = int(round(ky * height))
            px = min(max(px, 0), width - 1)
            py = min(max(py, 0), height - 1)
            value = int(depth[py, px])
            if value == 0:          # 关键点落在洞里 → 该点不参与（与评测的可见性口径一致）
                continue
            mm = to_mm(value)
            frame_values.append(mm)
            kpt_mm.append(mm)
        if len(frame_values) >= 2:
            span_mm.append(max(frame_values) - min(frame_values))

    stats = {}
    for name, hist in (("inside", hist_in), ("outside", hist_out)):
        total = hist.sum()
        mean_ch = float((np.arange(256) * hist).sum() / total)
        median_ch = hist_stats(hist, 50)
        p5_ch = hist_stats(hist, 5)
        p95_ch = hist_stats(hist, 95)
        stats[name] = {
            "mean_ch": mean_ch, "mean_mm": to_mm(mean_ch),
            "median_ch": median_ch, "median_mm": to_mm(median_ch),
            "p5_ch": p5_ch, "p5_mm": to_mm(p5_ch),
            "p95_ch": p95_ch, "p95_mm": to_mm(p95_ch),
            "pixels": int(total),
        }
    inside_share = stats["inside"]["pixels"] / (stats["inside"]["pixels"] + stats["outside"]["pixels"])

    keypoint_mean = float(np.mean(kpt_mm))
    keypoint_median = float(np.median(kpt_mm))
    span_median = float(np.median(span_mm))
    span_mean = float(np.mean(span_mm))

    rows = [
        ("inside", "mean", stats["inside"]["mean_ch"], stats["inside"]["mean_mm"]),
        ("inside", "median", stats["inside"]["median_ch"], stats["inside"]["median_mm"]),
        ("inside", "p5", stats["inside"]["p5_ch"], stats["inside"]["p5_mm"]),
        ("inside", "p95", stats["inside"]["p95_ch"], stats["inside"]["p95_mm"]),
        ("outside", "mean", stats["outside"]["mean_ch"], stats["outside"]["mean_mm"]),
        ("outside", "median", stats["outside"]["median_ch"], stats["outside"]["median_mm"]),
        ("outside", "p5", stats["outside"]["p5_ch"], stats["outside"]["p5_mm"]),
        ("outside", "p95", stats["outside"]["p95_ch"], stats["outside"]["p95_mm"]),
        ("delta", "inside_vs_outside_median", "", stats["outside"]["median_mm"] - stats["inside"]["median_mm"]),
        ("outside", "span_p5_p95", "", stats["outside"]["p95_mm"] - stats["outside"]["p5_mm"]),
        ("keypoint", "mean", "", keypoint_mean),
        ("keypoint", "median", "", keypoint_median),
        ("keypoint", "span_median_per_frame", "", span_median),
        ("keypoint", "span_mean_per_frame", "", span_mean),
    ]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / args.out_name
    with open(out_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group", "metric", "value_channel", "value_mm"])
        for group, metric, channel, mm in rows:
            writer.writerow([group, metric,
                             "" if channel == "" else f"{channel:.1f}",
                             f"{mm:.1f}"])

    print(f"数据：{root}  split={args.split}  帧数={len(images)}（取前 {args.limit} 帧）")
    print(f"像素占比：框内 {inside_share * 100:.1f}% / 框外 {(1 - inside_share) * 100:.1f}%"
          f"（洞：框内 {holes_in:,}、框外 {holes_out:,}）")
    print(f"框内中位 {stats['inside']['median_mm']:.0f}mm（通道值 {stats['inside']['median_ch']:.0f}）"
          f"  框外中位 {stats['outside']['median_mm']:.0f}mm（{stats['outside']['median_ch']:.0f}）"
          f"  → 手比桌面近 {stats['outside']['median_mm'] - stats['inside']['median_mm']:.0f}mm")
    print(f"桌面 5~95 分位跨度 {stats['outside']['p95_mm'] - stats['outside']['p5_mm']:.0f}mm"
          f"（{stats['outside']['p5_mm']:.0f}~{stats['outside']['p95_mm']:.0f}）")
    print(f"7 个关键点：均值 {keypoint_mean:.0f}mm、中位 {keypoint_median:.0f}mm，"
          f"同帧最高减最低的中位 {span_median:.0f}mm（{len(span_mm)} 帧参与）")
    print(f"已写出：{out_path}")


if __name__ == "__main__":
    main()
