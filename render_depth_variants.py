r"""五种第 4 通道的对比图：从图上能直接看出差别。

三张图：
    fig-20  五种第 4 通道并排（3 帧，不同姿态）
    fig-21  洞区局部放大（挑「洞占 30~65% 且贴着手」的窗口，能看到补得接不接得上）
    fig-22  五种各自的定位误差柱状图

用法：
    .venv\Scripts\python.exe render_depth_variants.py
"""
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

REPO = Path(r"H:\YJJ\Yolo_RGBD\MultiYoloRGB")
DATASETS = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\datasets")
RAW = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\raw")
FIGURES = REPO / "docs" / "归档-第一轮" / "figures"

COLUMNS = [
    ("生成深度", "hand_common_gen"),
    ("真实(滤波)", "hand_common"),
    ("真实(无滤波)", "hand_common_raw"),
    ("融合(无滤波)", "hand_common_fuse_raw"),
    ("融合(滤波)", "hand_common_fuse"),
]

# 实测 NME（test_all，100 张，conf 0.05）
SCORES = [
    ("融合(滤波)", 0.051640, "本方案"),
    ("生成深度", 0.054106, "只有形状、没有真值"),
    ("真实(滤波)", 0.059238, "数据集原本用的"),
    ("真实(无滤波)", 0.063302, "洞留着 0"),
    ("融合(无滤波)", 0.066029, "拿无滤波当底"),
]

HAND_COLORS = {
    "本方案": "#2f9e44",
    "只有形状、没有真值": "#4dabf7",
    "数据集原本用的": "#adb5bd",
    "洞留着 0": "#f76707",
    "拿无滤波当底": "#e03131",
}


def setup_font() -> None:
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False


def hole_mask(stem: str) -> np.ndarray:
    ts = stem.replace("color_", "")
    depth = np.load(next(RAW.glob(f"*/npy/depth_{ts}.npy")))
    return (depth == 0) | (depth == 65535)


def load_ch4(dataset: str, stem: str) -> np.ndarray:
    path = DATASETS / dataset / "rgbd" / "images" / "test" / f"{stem}.png"
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None or image.ndim != 3:
        raise FileNotFoundError(path)
    return image[:, :, 3]


def hand_bbox(stem: str) -> tuple[int, int, int, int] | None:
    """从标注读手的位置（归一化 xywh → 像素）。"""
    label = DATASETS / "hand_common" / "rgbd" / "labels" / "test" / f"{stem}.txt"
    if not label.is_file():
        return None
    parts = label.read_text().split()
    if len(parts) < 5:
        return None
    _, cx, cy, w, h = (float(v) for v in parts[:5])
    path = DATASETS / "hand_common" / "rgbd" / "images" / "test" / f"{stem}.png"
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    height, width = image.shape[:2]
    return (int((cx - w / 2) * width), int((cy - h / 2) * height),
            int(w * width), int(h * height))


def paint(axis, ch4: np.ndarray, title: str) -> None:
    """画第 4 通道：turbo 配色 + 洋红标无效像素。"""
    shown = ch4.astype(np.float64)
    axis.imshow(shown, cmap="turbo", vmin=1, vmax=255)
    if (ch4 == 0).any():
        overlay = np.zeros((*ch4.shape, 4))
        overlay[ch4 == 0] = [1.0, 0.0, 1.0, 1.0]
        axis.imshow(overlay)
    axis.set_title(title, fontsize=10.5)
    axis.set_xticks([])
    axis.set_yticks([])


def draw_full() -> None:
    stems = sorted(p.stem for p in
                   (DATASETS / "hand_common" / "rgbd" / "images" / "test").glob("*.png"))
    # 取三帧、彼此隔开，保证姿态不同
    picked = [stems[0], stems[len(stems) // 2], stems[-1]]

    figure, axes = plt.subplots(len(picked), len(COLUMNS),
                                figsize=(3.0 * len(COLUMNS), 2.3 * len(picked)))
    for row, stem in enumerate(picked):
        hole = hole_mask(stem)
        for col, (title, dataset) in enumerate(COLUMNS):
            ch4 = load_ch4(dataset, stem)
            axis = axes[row][col]
            paint(axis, ch4, title if row == 0 else "")
            axis.set_xlabel(f"洞区: 洋红={(ch4[hole] == 0).mean() * 100:.0f}%  "
                            f"饱和最远={(ch4[hole] == 255).mean() * 100:.0f}%"
                            if hole.any() else "无洞", fontsize=8)
        axes[row][0].set_ylabel(f"洞 {hole.mean() * 100:.1f}%", fontsize=9)

    figure.legend(handles=[Patch(facecolor="magenta", label="洋红 = 无效像素（没有深度）"),
                           Patch(facecolor="#a6177f", label="turbo 配色：蓝=近，红=远")],
                  loc="lower center", ncol=2, fontsize=9, frameon=False)
    figure.suptitle("手背同一批帧、同一套标注，只换第 4 通道", fontsize=13)
    figure.tight_layout(rect=(0, 0.04, 1, 1))
    figure.savefig(FIGURES / "fig-20-depth-variants.png", dpi=150)
    plt.close(figure)
    print("已生成 fig-20-depth-variants.png")


def draw_zoom() -> None:
    """挑「上游滤波把洞填成白点（饱和 255）」的窗口，这才是融合要改的地方。"""
    best = None
    size, step = 140, 20
    for path in sorted((DATASETS / "hand_common" / "rgbd" / "images" / "test").glob("*.png")):
        stem = path.stem
        hole = hole_mask(stem)
        if hole.mean() < 0.05:
            continue
        filtered = load_ch4("hand_common", stem)
        junk = hole & (filtered == 255)          # 上游填成「饱和最远」的假点
        if junk.sum() < size * size * 0.08:      # 这块里假点太少就看不出差别
            continue
        bbox = hand_bbox(stem)
        if bbox is None:
            continue
        bx, by, bw, bh = bbox
        integral = cv2.integral(junk.astype(np.uint8))
        for y in range(max(0, by - 40), min(hole.shape[0] - size, by + bh), step):
            for x in range(max(0, bx - 40), min(hole.shape[1] - size, bx + bw), step):
                total = (integral[y + size, x + size] - integral[y, x + size]
                         - integral[y + size, x] + integral[y, x])
                if total > (0 if best is None else best[0]):
                    best = (total, stem, x, y, total / (size * size))
    if best is None:
        print("没找到「滤波填成白点」的窗口，跳过放大图")
        return

    _, stem, x0, y0, junk_ratio = best
    hole = hole_mask(stem)
    figure, axes = plt.subplots(1, len(COLUMNS) + 1,
                                figsize=(2.9 * (len(COLUMNS) + 1), 3.3))
    rgb = cv2.imread(str(DATASETS / "hand_common" / "rgbd" / "images" / "test" / f"{stem}.png"),
                     cv2.IMREAD_UNCHANGED)[:, :, :3]
    axes[0].imshow(cv2.cvtColor(rgb[y0:y0 + size, x0:x0 + size], cv2.COLOR_BGR2RGB))
    axes[0].set_title("彩色图（对照）", fontsize=10.5)
    axes[0].set_xticks([])
    axes[0].set_yticks([])
    axes[0].set_xlabel("手与背景交界处", fontsize=8)

    for col, (title, dataset) in enumerate(COLUMNS, start=1):
        ch4 = load_ch4(dataset, stem)[y0:y0 + size, x0:x0 + size]
        paint(axes[col], ch4, title)
        hole_here = hole[y0:y0 + size, x0:x0 + size]
        if hole_here.any():
            axes[col].set_xlabel(
                f"洞里: 洋红 {(ch4[hole_here] == 0).mean() * 100:.0f}%  "
                f"饱和最远 {(ch4[hole_here] == 255).mean() * 100:.0f}%", fontsize=8)
        else:
            axes[col].set_xlabel("无洞", fontsize=8)

    figure.suptitle(
        f"局部放大 {size}×{size}：上游滤波把 {junk_ratio * 100:.0f}% 的像素填成了「饱和最远」（图中暗红）\n"
        f"对比「真实(滤波)」的暗红假远点 与「融合(滤波)」补进去的值",
        fontsize=11.5)
    figure.tight_layout()
    figure.savefig(FIGURES / "fig-21-depth-variants-zoom.png", dpi=150)
    plt.close(figure)
    print(f"已生成 fig-21-depth-variants-zoom.png（{stem[:24]}… 窗口 {x0},{y0}，"
          f"白斑 {junk_ratio * 100:.0f}%）")


def draw_scores() -> None:
    items = sorted(SCORES, key=lambda item: item[1])
    labels = [item[0] for item in items]
    values = [item[1] for item in items]
    colors = [HAND_COLORS[item[2]] for item in items]

    figure, axis = plt.subplots(figsize=(8.4, 4.2))
    bars = axis.barh(labels, values, color=colors)
    for bar, value, (_n, _v, note) in zip(bars, values, items):
        axis.text(value + 0.0006, bar.get_y() + bar.get_height() / 2,
                  f"{value:.6f}   ({note})", va="center", fontsize=9)
    axis.set_xlim(0, max(values) * 1.42)
    axis.set_xlabel("定位误差 NME（越小越好）")
    axis.set_title("26 + 五种第 4 通道，手背跨人测试集 100 张（全部 100/100 命中）", fontsize=11.5)
    axis.grid(axis="x", alpha=0.3)
    axis.invert_yaxis()
    figure.tight_layout()
    figure.savefig(FIGURES / "fig-22-depth-variants-scores.png", dpi=150)
    plt.close(figure)
    print("已生成 fig-22-depth-variants-scores.png")


def main() -> None:
    setup_font()
    FIGURES.mkdir(parents=True, exist_ok=True)
    draw_full()
    draw_zoom()
    draw_scores()


if __name__ == "__main__":
    main()
