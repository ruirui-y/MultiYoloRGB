# -*- coding: utf-8 -*-
r"""生成第二轮 drawio 要嵌的图。

drawio 是给人看的，用户明确要求「不要全是文字」。这里出三张：
  1. ch4-five.png    同一帧的五套第 4 通道并排（D0/C1/C3/C4/D1），一眼看出洞与饱和的差别
  2. split-samples.png  三个 split 各取一帧，叠上关键点，看编号是否一致
  3. ch4-hist.png    第 4 通道取值分布直方图，五套叠在一起

用法：
    .venv/Scripts/python.exe render_r2_figures.py
产出到 docs/figures-r2/
"""
import csv
import sys
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

REPO = Path(__file__).resolve().parent
OUT = REPO / "docs" / "figures-r2"
DS_ROOT = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\datasets")

DATASETS = [
    ("D0", "hand_r2", "原生 npy，洞不补"),
    ("C1", "hand_r2_filtered", "滤波"),
    ("C3", "hand_r2_median", "填中位数"),
    ("C4", "hand_r2_inpaint", "cv2.inpaint"),
    ("D1", "hand_r2_d1", "缩窄 1200~1700"),
]


def setup_font():
    """让 matplotlib 能显示中文，否则标题全是方块。"""
    for name in ("Microsoft YaHei", "Noto Sans SC", "SimHei"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False


def read_ch4(png_path):
    """读 4 通道 png 的第 4 层。"""
    img = cv2.imread(str(png_path), cv2.IMREAD_UNCHANGED)
    if img is None or img.ndim != 3 or img.shape[2] != 4:
        return None
    return img


def pick_frame():
    """挑一帧洞多的：洞里有没有东西，五套的差别才看得出来。"""
    img_dir = DS_ROOT / "hand_r2" / "rgbd" / "images" / "test"
    best, best_hole = None, -1
    for p in sorted(img_dir.glob("*.png"))[:25]:
        img = read_ch4(p)
        if img is None:
            continue
        hole = float(np.mean(img[:, :, 3] == 0))
        if hole > best_hole:
            best, best_hole = p.stem, hole
    return best, best_hole


def fig_five(stem):
    """五套第 4 通道并排，同一帧。"""
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.2))
    for ax, (code, ds, desc) in zip(axes, DATASETS):
        p = DS_ROOT / ds / "rgbd" / "images" / "test" / (stem + ".png")
        img = read_ch4(p)
        if img is None:
            ax.text(0.5, 0.5, "缺失", ha="center")
            ax.axis("off")
            continue
        ch4 = img[:, :, 3]
        hole = float(np.mean(ch4 == 0)) * 100
        sat = float(np.mean(ch4 == 255)) * 100
        show = np.ma.masked_where(ch4 == 0, ch4)
        cmap = plt.cm.turbo.copy()
        cmap.set_bad("magenta")
        im = ax.imshow(show, cmap=cmap, vmin=0, vmax=255)
        ax.set_title("%s  %s\n洞 %.2f%%  饱和 %.2f%%" % (code, desc, hole, sat), fontsize=11)
        ax.axis("off")
    cbar = fig.colorbar(im, ax=axes, fraction=0.012, pad=0.01)
    cbar.set_label("第 4 通道值（1~254 = 距离，255 = 饱和，洋红 = 洞）", fontsize=9)
    fig.suptitle("同一帧的第 4 通道：%s" % stem, fontsize=13)
    fig.savefig(OUT / "ch4-five.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_seven(stem):
    """七套第 4 通道并排，同一帧：四个补洞 + 两个用生成深度的。"""
    all_sets = DATASETS + [("C6", "hand_r2_gen", "纯生成"),
                           ("C5", "hand_r2_fuse", "融合 取长补短")]
    fig, axes = plt.subplots(1, 7, figsize=(27, 3.9))
    cmap = plt.cm.turbo.copy()
    cmap.set_bad("magenta")
    last = None
    for ax, (code, ds, desc) in zip(axes, all_sets):
        p = DS_ROOT / ds / "rgbd" / "images" / "test" / (stem + ".png")
        img = read_ch4(p)
        if img is None:
            ax.text(0.5, 0.5, "缺失", ha="center")
            ax.axis("off")
            continue
        ch4 = img[:, :, 3]
        hole = float(np.mean(ch4 == 0)) * 100
        sat = float(np.mean(ch4 == 255)) * 100
        show = np.ma.masked_where(ch4 == 0, ch4)
        last = ax.imshow(show, cmap=cmap, vmin=0, vmax=255)
        ax.set_title("%s  %s\n洞 %.2f%%\n饱和 %.2f%%" % (code, desc, hole, sat), fontsize=10)
        ax.axis("off")
    if last is not None:
        # 标尺放在图下方，免得压住最右边那一块
        cb = fig.colorbar(last, ax=axes, orientation="horizontal",
                          fraction=0.05, pad=0.08, aspect=60)
        cb.set_label("第 4 通道值（1~254 = 距离，255 = 饱和，洋红 = 洞）", fontsize=9)
    fig.suptitle("同一帧的第 4 通道：四个补洞做法 + 两个用生成深度的做法", fontsize=13)
    fig.savefig(OUT / "ch4-seven.png", dpi=100, bbox_inches="tight")
    plt.close(fig)


def fig_fuse(stem):
    """融合是怎么做的：真实深度的洞，用生成深度补上，洞外一个像素不改。"""
    base = read_ch4(DS_ROOT / "hand_r2" / "rgbd" / "images" / "test" / (stem + ".png"))
    fuse = read_ch4(DS_ROOT / "hand_r2_fuse" / "rgbd" / "images" / "test" / (stem + ".png"))
    gen = read_ch4(DS_ROOT / "hand_r2_gen" / "rgbd" / "images" / "test" / (stem + ".png"))
    if base is None or fuse is None or gen is None:
        print("  融合图缺数据，跳过")
        return

    real = base[:, :, 3]
    fused = fuse[:, :, 3]
    hole = real == 0

    cmap = plt.cm.turbo.copy()
    cmap.set_bad("#dddddd")                                            # 灰色 = 这一块不看

    fig, axes = plt.subplots(1, 4, figsize=(20, 4.4))
    last = axes[0].imshow(np.ma.masked_where(hole, real), cmap=cmap, vmin=0, vmax=255)
    axes[0].set_title("① 真实深度（原生 npy）\n灰色 = 洞，占 %.2f%%" % (hole.mean() * 100), fontsize=11)

    axes[1].imshow(gen[:, :, 3], cmap=cmap, vmin=0, vmax=255)
    axes[1].set_title("② 生成深度（26 从彩色图算的）\n处处有值，但没有米这个单位", fontsize=11)

    axes[2].imshow(fused, cmap=cmap, vmin=0, vmax=255)
    axes[2].set_title("③ 融合结果：洞外真实 + 洞里生成\n洞 0%，接缝看不出断层", fontsize=11)

    diff = np.abs(fused.astype(int) - real.astype(int))
    diff[hole] = 0                                                      # 洞里本来就该变，不算差异
    shown = axes[3].imshow(diff, cmap="magma", vmin=0, vmax=8)
    axes[3].set_title("④ 洞以外改了多少\n最大差 %d，全黑 = 一个像素没动" % diff.max(), fontsize=11)

    for ax in axes:
        ax.axis("off")
    cb = fig.colorbar(last, ax=axes[:3], fraction=0.014, pad=0.01)
    cb.set_label("第 4 通道值（1~254 = 距离）", fontsize=9)
    cb2 = fig.colorbar(shown, ax=axes[3], fraction=0.046, pad=0.02)
    cb2.set_label("差值", fontsize=9)
    fig.suptitle("融合怎么做的：只动洞里那 %.1f%%，洞外一个像素不改" % (hole.mean() * 100), fontsize=13)
    fig.savefig(OUT / "fuse-how.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_split_samples():
    """三个 split 各取一帧，叠上关键点，验证编号顺序一致。"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    picks = []
    for split in ("train", "val", "test"):
        img_dir = DS_ROOT / "hand_r2" / "rgb" / "images" / split
        lab_dir = DS_ROOT / "hand_r2" / "rgb" / "labels" / split
        for p in sorted(img_dir.glob("*.jpg"))[:3]:
            lab = lab_dir / (p.stem + ".txt")
            if lab.is_file():
                picks.append((split, p, lab))
                break
    for ax, (split, p, lab) in zip(axes, picks):
        bgr = cv2.imread(str(p))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        ax.imshow(rgb)
        parts = lab.read_text().split()
        cx, cy, bw, bh = [float(v) for v in parts[1:5]]
        kps = [float(v) for v in parts[5:]]
        ax.plot([(cx - bw / 2) * w, (cx + bw / 2) * w, (cx + bw / 2) * w, (cx - bw / 2) * w,
                 (cx - bw / 2) * w],
                [(cy - bh / 2) * h, (cy - bh / 2) * h, (cy + bh / 2) * h, (cy + bh / 2) * h,
                 (cy - bh / 2) * h], "-", color="lime", lw=1)
        for i in range(7):
            x, y = kps[i * 3] * w, kps[i * 3 + 1] * h
            ax.plot(x, y, "o", color="red", ms=9, mfc="none", mew=2)
            ax.text(x + 6, y - 6, "K%d" % i, color="yellow", fontsize=11,
                    fontweight="bold", path_effects=None)
        ax.set_title("%s　%s" % (split, p.stem), fontsize=10)
        ax.axis("off")
    fig.suptitle("三个 split 的关键点：编号顺序必须一致（K0 虎口 / K1 食指指尖 / K2 食指根 ...）",
                 fontsize=13)
    fig.savefig(OUT / "split-samples.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_hist():
    """五套第 4 通道的取值分布。"""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    for code, ds, desc in DATASETS:
        img_dir = DS_ROOT / ds / "rgbd" / "images" / "test"
        vals = []
        for p in sorted(img_dir.glob("*.png"))[:15]:
            img = read_ch4(p)
            if img is not None:
                vals.append(img[:, :, 3].ravel())
        if not vals:
            continue
        v = np.concatenate(vals)
        ax.hist(v, bins=64, range=(0, 256), histtype="step", lw=1.6,
                label="%s %s" % (code, desc))
    ax.set_yscale("log")
    ax.set_xlabel("第 4 通道值（0 = 洞，255 = 饱和）")
    ax.set_ylabel("像素数（对数）")
    ax.set_title("五套数据集的第 4 通道分布：洞和饱和一眼可见")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "ch4-hist.png", dpi=110)
    plt.close(fig)


def read_base_csv():
    """读 runs/r2_eval/runs_base.csv，返回 {模型: [ (seed, nme), ... ]}。"""
    csv_path = REPO / "runs" / "r2_eval" / "runs_base.csv"
    groups = {}
    if not csv_path.is_file():
        return groups
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            try:
                nme = float(row["nme"])
            except (KeyError, ValueError):
                continue
            groups.setdefault(row["model"], []).append((int(row["seed"]), nme))
    for v in groups.values():
        v.sort()
    return groups


def fig_base():
    """三代 8/11/26 各 3 seed 的成绩：三个点 + 均值横线。

    画点不画柱，因为组内跨度（37%~74%）比模型间差距（11%~20%）大，
    柱子会让人误以为差距很大。
    """
    groups = read_base_csv()
    if not groups:
        print("  跳过 fig-base.png：runs_base.csv 还不存在")
        return
    order = [m for m in ("v8", "11", "26") if m in groups]
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    for i, model in enumerate(order):
        items = groups[model]
        xs = [i + (s - 1) * 0.13 for s, _ in items]
        ys = [v for _, v in items]
        ax.scatter(xs, ys, s=95, zorder=3,
                   color=["#6c8ebf", "#d79b00", "#82b366"][i % 3])
        for s, v in items:
            ax.annotate("s%d" % s, (i + (s - 1) * 0.13, v), textcoords="offset points",
                        xytext=(0, -16), ha="center", fontsize=8, color="#555555")
        # 均值画在点的右侧一小段横线，不和散点抢位置
        mean = sum(ys) / len(ys)
        ax.hlines(mean, i + 0.30, i + 0.44, colors="black", lw=2.4, zorder=4)
        ax.annotate("%.6f" % mean, (i + 0.46, mean), va="center", ha="left",
                    fontsize=10, fontweight="bold")
    ax.set_xlim(-0.55, len(order) - 0.35)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["YOLOv8n", "YOLO11n", "YOLO26n"])
    ax.margins(y=0.16)
    ax.set_ylabel("NME（越小越好）")
    ax.set_title("三代在 hand_r2 上各跑 3 个 seed：黑线是均值，点是每个 seed")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(OUT / "base-three.png", dpi=110)
    plt.close(fig)


def read_dataset_csv():
    """读评测汇总，返回 {代号: {seed: nme}}。dataset 与 fusion 两个阶段的结果都读进来。"""
    groups = {}
    for name in ("runs_dataset.csv", "runs_fusion.csv"):
        csv_path = REPO / "runs" / "r2_eval" / name
        if not csv_path.is_file():
            continue
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    nme = float(row["nme"])
                except (KeyError, ValueError):
                    continue
                code = row["experiment"].split("_")[0].upper()
                groups.setdefault(code, {})[int(row["seed"])] = nme
    return groups


def fig_candidates():
    """四个候选 vs 基准，按同 seed 配对画增减幅度。

    画配对幅度不画绝对 NME，因为种子波动（26 自身 43.9%）比候选之间的差距还大，
    只有同一个种子上的配对比值才看得出方向。
    """
    base = {}
    csv_path = REPO / "runs" / "r2_eval" / "runs_base.csv"
    if csv_path.is_file():
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["model"] == "26":
                    try:
                        base[int(row["seed"])] = float(row["nme"])
                    except (KeyError, ValueError):
                        pass
    cand = read_dataset_csv()
    if not base or not cand:
        print("  跳过 fig-candidates.png：还缺 runs_base.csv 或 runs_dataset.csv")
        return

    order = [("C1", "C1 滤波"), ("C3", "C3 填中位数"),
             ("C4", "C4 cv2.inpaint"), ("D1", "D1 缩窄 1200~1700"),
             ("C6", "C6 纯生成"), ("C5", "C5 融合")]
    order = [(c, n) for c, n in order if c in cand]

    fig, ax = plt.subplots(figsize=(11.5, 4.8))
    width = 0.24
    seeds = sorted(base)
    colors = ["#6c8ebf", "#82b366", "#d79b00"]
    for k, s in enumerate(seeds):
        xs, ys = [], []
        for i, (code, _) in enumerate(order):
            if s not in cand.get(code, {}):
                continue
            xs.append(i + (k - 1) * width)
            ys.append((cand[code][s] / base[s] - 1) * 100)
        ax.bar(xs, ys, width=width, label="seed %d" % s, color=colors[k % 3])
    ax.axhline(0, color="black", lw=1.2)
    ax.axhline(10, color="red", lw=1, ls="--")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([n for _, n in order], fontsize=9)
    ax.set_ylabel("相对基准 D0 的变化（正 = 更差）")
    ax.set_title("六个候选 vs \"什么都不修\"（同 seed 配对）")
    ax.grid(alpha=0.3, axis="y")
    # 纵轴上下都要按实际数据放开：C5 的 seed0 是 −23.3%，写死 −14 会把它切掉
    values = [(cand[code][s] / base[s] - 1) * 100
              for code, _ in order for s in seeds if s in cand.get(code, {})]
    low = min(values + [0])
    top = max(values + [10])
    ax.set_ylim(low - abs(low) * 0.18 - 2, top * 1.30)
    head = ax.get_ylim()[1] * 0.955
    # +10% 通过线的标注：放在左下角的空地上（那里没有任何柱子），
    # 贴着 10% 那条线放会压住 C1 的 seed1 柱子。
    ax.text(0.012, 0.03, "+10% 通过线（超过就算真的变差）", transform=ax.transAxes,
            fontsize=8, color="red", ha="left", va="bottom")
    for i, (code, _) in enumerate(order):
        pairs = [(cand[code][s] / base[s] - 1) * 100 for s in seeds if s in cand.get(code, {})]
        if not pairs:
            continue
        m = sum(pairs) / len(pairs)
        ax.plot([i - 0.34, i + 0.34], [m, m], color="black", lw=2.2, zorder=5)
        ax.annotate("均值 %+.1f%%" % m, (i, head), textcoords="offset points",
                    xytext=(0, -13), ha="center", fontsize=9, fontweight="bold")
        ax.plot([i, i], [m, head], color="black", lw=0.6, ls=":", zorder=1)
    ax.legend(fontsize=9, loc="upper center", ncol=3, frameon=False,
              bbox_to_anchor=(0.5, -0.10))
    fig.tight_layout()
    fig.savefig(OUT / "candidates.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def fig_surgery():
    """S5 / S6 vs 基准 D0，同 seed 配对。

    S5 在数学上等价于「缩放第 0 层权重第 4 列」，表达能力没变，
    所以它应当落在噪声里；S6 加了零门控支路，才是真的有新增表达。
    把两者画在一起，才能一眼看出「差异是结构带来的还是重新参数化带来的」。
    """
    base = {}
    csv_path = REPO / "runs" / "r2_eval" / "runs_base.csv"
    if csv_path.is_file():
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                if row["model"] == "26":
                    try:
                        base[int(row["seed"])] = float(row["nme"])
                    except (KeyError, ValueError):
                        pass

    cand = {}
    csv_path = REPO / "runs" / "r2_eval" / "runs_surgery.csv"
    if csv_path.is_file():
        with open(csv_path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                try:
                    nme = float(row["nme"])
                except (KeyError, ValueError):
                    continue
                code = row["experiment"].split("_")[0].upper()
                cand.setdefault(code, {})[int(row["seed"])] = nme

    if not base or not cand:
        print("  跳过 surgery.png：还缺 runs_base.csv 或 runs_surgery.csv")
        return

    order = [("S5", "S5 通道缩放\n（对照组，数学等价）"),
             ("S6", "S6 零门控深度支路\n（真加参数）")]
    order = [(c, n) for c, n in order if c in cand]
    if not order:
        print("  跳过 surgery.png：runs_surgery.csv 里没有 S5/S6")
        return

    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    width = 0.24
    seeds = sorted(base)
    colors = ["#6c8ebf", "#82b366", "#d79b00"]
    for k, s in enumerate(seeds):
        xs, ys = [], []
        for i, (code, _) in enumerate(order):
            if s not in cand.get(code, {}):
                continue
            xs.append(i + (k - 1) * width)
            ys.append((cand[code][s] / base[s] - 1) * 100)
        ax.bar(xs, ys, width=width, label="seed %d" % s, color=colors[k % 3])

    ax.axhline(0, color="black", lw=1.2)
    ax.axhline(10, color="red", lw=1, ls="--")
    # 噪声地板：基准 26 自己三个 seed 的跨度就是 43.9%，也画出来当参照
    ax.axhspan(-43.9, 43.9, color="grey", alpha=0.10, zorder=0)
    # 说明放左下角的空地上（那里没有任何柱子，纵向 -40~-10 是空的）；
    # 放中间会压 S6 的 seed0 柱子，放右上角会压 S6 的均值标签。
    ax.text(0.012, 0.115, "灰色带 = 基准自身的种子波动（43.9%）\n落在这条带里 = 与基准无法区分",
            transform=ax.transAxes, fontsize=8, color="#555555",
            ha="left", va="bottom")

    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([n for _, n in order], fontsize=9)
    ax.set_ylabel("相对基准 D0 的变化（正 = 更差）")
    ax.set_title("方向二：S5 是对照组，S6 才是真正的结构改动")
    ax.grid(alpha=0.3, axis="y")

    values = [(cand[code][s] / base[s] - 1) * 100
              for code, _ in order for s in seeds if s in cand.get(code, {})]
    low = min(values + [-43.9, 0])
    top = max(values + [10, 43.9])
    ax.set_ylim(low - abs(low) * 0.12 - 3, top * 1.18)
    head = ax.get_ylim()[1] * 0.94

    for i, (code, _) in enumerate(order):
        pairs = [(cand[code][s] / base[s] - 1) * 100 for s in seeds if s in cand.get(code, {})]
        if not pairs:
            continue
        m = sum(pairs) / len(pairs)
        ax.plot([i - 0.34, i + 0.34], [m, m], color="black", lw=2.2, zorder=5)
        ax.annotate("均值 %+.1f%%" % m, (i, head), textcoords="offset points",
                    xytext=(0, -12), ha="center", fontsize=9, fontweight="bold")
        ax.plot([i, i], [m, head], color="black", lw=0.6, ls=":", zorder=1)

    ax.text(0.012, 0.03, "+10% 通过线（超过就算真的变差）", transform=ax.transAxes,
            fontsize=8, color="red", ha="left", va="bottom")
    ax.legend(fontsize=9, loc="upper center", ncol=3, frameon=False,
              bbox_to_anchor=(0.5, -0.13))
    fig.tight_layout()
    fig.savefig(OUT / "surgery.png", dpi=110, bbox_inches="tight")
    plt.close(fig)


def read_cross_csv():
    """读交叉评测结果，返回 ({(模型, 测试集): nme}, 模型列表, 代号列表)。"""
    csv_path = REPO / "runs" / "r2_eval" / "cross" / "summary.csv"
    table = {}
    models, codes = [], []
    if not csv_path.is_file():
        return table, models, codes
    with open(csv_path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if not row["nme"]:
                continue
            model, code = row["model"], row["test_on"]
            table[(model, code)] = float(row["nme"])
            if model not in models:
                models.append(model)
            if code not in codes:
                codes.append(code)
    order = [c for c in ("D0", "C1", "C3", "C4", "D1", "C6", "C5") if c in codes]
    return table, models, order


def fig_cross():
    """同一批数字换两种分组：按模型分（变化小）和按测试集分（变化大）。

    这张图要回答「掉分是训练时造成的，还是测试时看不懂」。
    左边每个簇是一个模型在 7 套测试集上的成绩，簇内几乎一条线；
    右边每个簇是一套测试集上 21 个模型的成绩，簇内拉得很开。
    同一批数字，只是换了分组轴。
    """
    table, models, codes = read_cross_csv()
    if not table:
        print("  跳过 cross-eval.png：还没有 runs/r2_eval/cross/summary.csv")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), sharey=True)

    def spread(n, half=0.34):
        """把 n 个点均匀摊在 [-half, +half] 里；点少就居中，点多就挤紧。"""
        if n <= 1:
            return [0.0]
        step = 2 * half / (n - 1)
        return [-half + i * step for i in range(n)]

    ax = axes[0]
    for k, model in enumerate(models):
        ys = [table[(model, c)] for c in codes if (model, c) in table]
        if not ys:
            continue
        xs = [k + d for d in spread(len(ys), half=0.30)]
        ax.scatter(xs, ys, s=40, color="#6c8ebf", zorder=3)
        ax.vlines(k, min(ys), max(ys), color="#999999", lw=1.0, zorder=2)
        dy = 9 if k % 2 == 0 else 21
        ax.annotate("极差 %.1f%%" % ((max(ys) - min(ys)) / min(ys) * 100),
                    (k, max(ys)), textcoords="offset points", xytext=(0, dy),
                    ha="center", fontsize=7.5, color="#555555")
    # 模型名太长，只在 x 轴上留「他是拿哪套数据训的」，种子里都一样是 seed 0
    # 21 个模型名太长，x 轴只写「哪套数据训的」+ 种子号（竖排两行）
    def short(m):
        code = "D0" if m.startswith("base") else m.split("_")[0].upper()
        seed = m.rsplit("_s", 1)[-1]
        return code + "\ns" + seed
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([short(m) for m in models], fontsize=7.5)
    ax.set_xlabel("模型（都是 26，只有训练时用的第 4 通道和随机种子不同）")
    # 标题里的数字按实际数据现算，写死会在加了新条件之后变成谎话
    rows_all = []
    for m in models:
        v = [table[(m, c)] for c in codes if (m, c) in table]
        if v:
            rows_all.append((max(v) - min(v)) / min(v) * 100)
    ax.set_title("按模型分组：换测试集只上下动 %.0f~%.0f%%（平均 %.1f%%）"
                 % (min(rows_all), max(rows_all), sum(rows_all) / len(rows_all)), fontsize=11)
    ax.set_ylabel("NME（越小越好）")
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    for k, code in enumerate(codes):
        ys = [table[(m, code)] for m in models if (m, code) in table]
        if not ys:
            continue
        xs = [k + d for d in spread(len(ys), half=0.38)]
        ax.scatter(xs, ys, s=34, color="#d79b00", zorder=3, alpha=0.9)
        ax.vlines(k, min(ys), max(ys), color="#999999", lw=1.0, zorder=2)
        ax.annotate("极差 %.0f%%" % ((max(ys) - min(ys)) / min(ys) * 100),
                    (k, max(ys)), textcoords="offset points", xytext=(0, 11),
                    ha="center", fontsize=9, fontweight="bold", color="#b85450")
    ax.set_xticks(range(len(codes)))
    ax.set_xticklabels(codes)
    ax.set_xlabel("测试集（第 4 通道不同）")
    cols_all = []
    for c in codes:
        v = [table[(m, c)] for m in models if (m, c) in table]
        if v:
            cols_all.append((max(v) - min(v)) / min(v) * 100)
    ax.set_title("按测试集分组：换模型能上下动 %.0f~%.0f%%"
                 % (min(cols_all), max(cols_all)), fontsize=11)
    ax.grid(alpha=0.3, axis="y")

    axes[0].margins(y=0.16)
    fig.suptitle("同一批 %d 次评测（%d 套 × 3 seed），换一种分组就看出：掉分来自训练时"
                 % (len(table), len(codes)), fontsize=12, y=0.99)
    fig.tight_layout()
    fig.savefig(OUT / "cross-eval.png", dpi=110)
    plt.close(fig)


def read_s7_csv():
    """读 4 组 S7/E120/D0 的 summary.csv，返回 {组名: [3 个 seed 的成绩]}。"""
    picks = [
        ("D0", [REPO / "runs" / "r2_eval" / ("base_26_s%d" % i) / "summary.csv" for i in range(3)]),
        ("E120", [REPO / "runs" / "r2_eval" / ("e120_26_s%d" % i) / "summary.csv" for i in range(3)]),
        ("S7best", [REPO / "runs" / "r2_eval" / ("s7_s%d_best" % i) / "summary.csv" for i in range(3)]),
        ("S7last", [REPO / "runs" / "r2_eval" / ("s7_s%d_last" % i) / "summary.csv" for i in range(3)]),
    ]
    out = {}
    for name, paths in picks:
        vals = []
        for p in paths:
            if not p.is_file():
                vals = []
                break
            with open(p, encoding="utf-8-sig") as f:
                vals.append(float(next(csv.DictReader(f))["nme"]))
        if len(vals) == 3:
            out[name] = vals
    return out


def fig_s7():
    """S7（洞掩码感知双深度融合）对 E120 的公平对照。

    横轴四组：D0 基准（早停 20）、E120（跑满 120）、S7 best、S7 last。
    E120 是 S7 唯一公平的尺子 —— 两者都是跑满 120 轮。
    """
    groups = read_s7_csv()
    if len(groups) < 4:
        print("  跳过 s7-vs-e120.png：四组 summary.csv 还没齐")
        return
    order = ["D0", "E120", "S7best", "S7last"]
    labels = ["D0 基准\n早停 20", "E120\n跑满 120", "S7 best", "S7 last"]
    colors = ["#999999", "#2d6a9f", "#8b5a2b", "#c9a227"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, key in enumerate(order):
        vals = groups[key]
        xs = [i + (j - 1) * 0.13 for j in range(3)]
        ax.scatter(xs, vals, s=95, zorder=3, color=colors[i])
        for j, v in enumerate(vals):
            ax.annotate("s%d" % j, (i + (j - 1) * 0.13, v), textcoords="offset points",
                        xytext=(0, -16), ha="center", fontsize=8, color="#555555")
        mean = sum(vals) / 3
        ax.hlines(mean, i + 0.30, i + 0.44, colors="black", lw=2.4, zorder=4)
        ax.annotate("%.6f" % mean, (i + 0.46, mean), va="center", ha="left",
                    fontsize=10, fontweight="bold")
    ax.axhline(groups["E120"][0] * 0 + sum(groups["E120"]) / 3, color="#2d6a9f",
               ls="--", lw=1.2, alpha=0.7, zorder=1)
    ax.set_xlim(-0.55, len(order) - 0.30)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels)
    ax.margins(y=0.18)
    ax.set_ylabel("NME（越小越好）")
    ax.set_title("S7 对 E120：2 个种子低 9~10%，第 3 个高 23%，均值反而差 1.17%")
    fig.tight_layout()
    fig.savefig(OUT / "s7-vs-e120.png", dpi=130)
    plt.close(fig)


def read_s8_csv():
    """读 4 组 S8/E120/D0 的 summary.csv，返回 {组名: [3 个 seed 的成绩]}。"""
    picks = [
        ("D0", [REPO / "runs" / "r2_eval" / ("base_26_s%d" % i) / "summary.csv" for i in range(3)]),
        ("E120", [REPO / "runs" / "r2_eval" / ("e120_26_s%d" % i) / "summary.csv" for i in range(3)]),
        ("S8best", [REPO / "runs" / "r2_eval" / ("s8_dhca_26_s%d_best" % i) / "summary.csv" for i in range(3)]),
        ("S8last", [REPO / "runs" / "r2_eval" / ("s8_dhca_26_s%d_last" % i) / "summary.csv" for i in range(3)]),
    ]
    out = {}
    for name, paths in picks:
        vals = []
        for p in paths:
            if not p.is_file():
                vals = []
                break
            with open(p, encoding="utf-8-sig") as f:
                vals.append(float(next(csv.DictReader(f))["nme"]))
        if len(vals) == 3:
            out[name] = vals
    return out


def fig_s8():
    """S8（双深度-洞掩码坐标注意力）对 E120 的公平对照。

    横轴四组：D0 基准（早停 20）、E120（跑满 120）、S8 best、S8 last。
    三列点必须同向才算结论 —— 这次三个 seed 全部低于 E120。
    """
    groups = read_s8_csv()
    if len(groups) < 4:
        print("  跳过 s8-vs-e120.png：四组 summary.csv 还没齐")
        return
    order = ["D0", "E120", "S8best", "S8last"]
    labels = ["D0 基准\n早停 20", "E120\n跑满 120", "S8 best", "S8 last"]
    colors = ["#999999", "#2d6a9f", "#2f6f4f", "#7fae8f"]
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for i, key in enumerate(order):
        vals = groups[key]
        xs = [i + (j - 1) * 0.13 for j in range(3)]
        ax.scatter(xs, vals, s=95, zorder=3, color=colors[i])
        for j, v in enumerate(vals):
            ax.annotate("s%d" % j, (i + (j - 1) * 0.13, v), textcoords="offset points",
                        xytext=(0, -16), ha="center", fontsize=8, color="#555555")
        mean = sum(vals) / 3
        ax.hlines(mean, i + 0.30, i + 0.44, colors="black", lw=2.4, zorder=4)
        ax.annotate("%.6f" % mean, (i + 0.46, mean), va="center", ha="left",
                    fontsize=10, fontweight="bold")
    ax.axhline(sum(groups["E120"]) / 3, color="#2d6a9f", ls="--", lw=1.2, alpha=0.7, zorder=1)
    ax.set_xlim(-0.55, len(order) - 0.30)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(labels)
    ax.margins(y=0.18)
    ax.set_ylabel("NME（越小越好）")
    ax.set_title("S8 对 E120：三个种子全部更低（均值 −11.23%），但门控幅度只有 ±3%")
    fig.tight_layout()
    fig.savefig(OUT / "s8-vs-e120.png", dpi=130)
    plt.close(fig)


def read_s8_ablation():
    """读 runs/r2_eval/s8_ablation.csv，返回 {组名: {"best": [...], "last": [...]}}。

    消融五组：E120（4 通道基线）/ S8-full（原版 DH-CA，幅度 0.25）/ S8-id（关掉调制）/
    S8-nogen（先验里生成深度置零）/ S8-open（幅度放开到 1.0）。每组 3 个 seed。
    """
    path = REPO / "runs" / "r2_eval" / "s8_ablation.csv"
    if not path.is_file():
        return {}
    want = ["E120", "S8-full", "S8-id", "S8-nogen", "S8-open"]
    out = {}
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            group = row.get("group", "")
            kind = row.get("weights", "")
            if group not in want or kind not in ("best", "last"):
                continue
            if not row.get("nme"):
                continue
            out.setdefault(group, {}).setdefault(kind, []).append(float(row["nme"]))
    # 每个 seed 一行，按 seed 排序保证点是 s0/s1/s2 顺序
    return {g: {k: v for k, v in d.items() if len(v) == 3} for g, d in out.items()}


def fig_s8_ablation():
    """S8 消融归因：关掉调制（id）与去掉生成深度（nogen）各跑 3 seed。

    左图 best、右图 last。实测结果：nogen 明显比 E120 更差（best +12.60%），
    说明生成深度这一路是真在起作用；id 只在噪声带内（best −5.62%，
    而且 id 组自身跨度 41%，远大于它和 S8-full 的 5.95% 差距）。
    """
    groups = read_s8_ablation()
    order_all = ["E120", "S8-full", "S8-id", "S8-nogen", "S8-open"]
    order = [k for k in order_all if groups.get(k, {}).get("best")]
    if len(order) < 4:
        print("  跳过 s8-ablation.png：s8_ablation.csv 四组还没齐")
        return
    colors = {"E120": "#2d6a9f", "S8-full": "#2f6f4f", "S8-id": "#b35c00",
              "S8-nogen": "#8a2f6f", "S8-open": "#1f7a8c"}
    labels = {"E120": "E120\n4 通道基线", "S8-full": "S8-full\n原版 DH-CA",
              "S8-id": "S8-id\n关掉调制", "S8-nogen": "S8-nogen\n去掉生成深度",
              "S8-open": "S8-open\n放开幅度到 ±100%"}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=True)
    for ax, kind in zip(axes, ("best", "last")):
        base_mean = None
        for i, key in enumerate(order):
            vals = groups.get(key, {}).get(kind)
            if not vals:
                continue
            xs = [i + (j - 1) * 0.13 for j in range(len(vals))]
            ax.scatter(xs, vals, s=90, zorder=3, color=colors[key])
            for j, v in enumerate(vals):
                ax.annotate("s%d" % j, (xs[j], v), textcoords="offset points",
                            xytext=(0, -16), ha="center", fontsize=8, color="#555555")
            mean = sum(vals) / 3
            if key == "E120":
                base_mean = mean
                ax.axhline(mean, color=colors[key], ls="--", lw=1.2, alpha=0.7, zorder=1)
            ax.hlines(mean, i + 0.30, i + 0.44, colors="black", lw=2.4, zorder=4)
            ax.annotate("%.6f" % mean, (i + 0.46, mean), va="center", ha="left",
                        fontsize=9.5, fontweight="bold")
        ax.set_xlim(-0.55, len(order) - 0.22)
        ax.set_xticks(range(len(order)))
        ax.set_xticklabels([labels[k] for k in order], fontsize=9)
        ax.margins(y=0.20)
        ax.set_title("%s（每组 3 seed）" % ("best.pt" if kind == "best" else "last.pt"))
    axes[0].set_ylabel("NME（越小越好）")
    # 标题里的最后一句按实测数字生成，不预判 S8-open 的结果
    title = "S8 消融归因：去掉生成深度明显更差，关掉调制落在噪声带内"
    if groups.get("S8-open", {}).get("best") and groups.get("S8-full", {}).get("best"):
        v_open = groups["S8-open"]["best"]
        v_full = groups["S8-full"]["best"]
        delta = (sum(v_open) / len(v_open) - sum(v_full) / len(v_full)) / (sum(v_full) / len(v_full))
        title += "；放开幅度相对 S8-full %+.1f%%" % (delta * 100)
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(OUT / "s8-ablation.png", dpi=130)
    plt.close(fig)


def read_s8_5seed():
    """读 runs/r2_eval/s8_5seed.csv，返回 {组: {best/last: {seed: NME}}}。"""
    path = REPO / "runs" / "r2_eval" / "s8_5seed.csv"
    out = {}
    if not path.is_file():
        return out
    with open(path, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            group = row.get("group", "")
            kind = row.get("weights", "")
            if group not in ("E120", "S8-full") or kind not in ("best", "last") or not row.get("nme"):
                continue
            out.setdefault(group, {}).setdefault(kind, {})[int(row["seed"])] = float(row["nme"])
    return out


def read_pertest():
    """读 stats_5seed.py 写出的配对检验结果，返回 {best/last: 行}。"""
    path = REPO / "runs" / "r2_eval" / "s8_5seed_pertest.csv"
    out = {}
    if path.is_file():
        with open(path, encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                out[row["weights"]] = row
    return out


def fig_s8_5seed():
    """5-seed 定音图：同一个 seed 的 E120 / S8-full 用灰线连起来（配对看方向）。"""
    data = read_s8_5seed()
    if len(data.get("E120", {}).get("best", {})) < 5 or len(data.get("S8-full", {}).get("best", {})) < 5:
        print("  跳过 s8-5seed.png：s8_5seed.csv 还没凑齐 5 个 seed")
        return
    tests = read_pertest()
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9))
    for ax, kind in zip(axes, ("best", "last")):
        e, s = data["E120"][kind], data["S8-full"][kind]
        seeds = sorted(set(e) & set(s))
        for idx, seed in enumerate(seeds):
            ax.plot([0, 1], [e[seed], s[seed]], color="#b8b8b8", lw=1.3, zorder=1)
            # 标签错开三层：s0/s1/s2 的 NME 常常只差 0.0004，不错开就叠成一团
            ax.annotate("s%d" % seed, (0, e[seed]), textcoords="offset points",
                        xytext=(-16, -4 - (idx % 3) * 10), fontsize=8, color="#666666")
        ax.scatter([0] * len(seeds), [e[x] for x in seeds], s=95, color="#2d6a9f", zorder=3)
        ax.scatter([1] * len(seeds), [s[x] for x in seeds], s=95, color="#2f6f4f", zorder=3)
        mean_e = sum(e.values()) / len(e)
        mean_s = sum(s.values()) / len(s)
        ax.hlines(mean_e, -0.22, 0.22, colors="#2d6a9f", lw=2.2)
        ax.hlines(mean_s, 0.78, 1.22, colors="#2f6f4f", lw=2.2)
        ax.annotate("%.6f" % mean_e, (0.24, mean_e), va="center",
                    fontsize=9.5, fontweight="bold", color="#2d6a9f")
        ax.annotate("%.6f" % mean_s, (0.76, mean_s), va="center", ha="right",
                    fontsize=9.5, fontweight="bold", color="#2f6f4f")
        row = tests.get(kind)
        if row:
            better = sum(1 for x in seeds if s[x] < e[x])
            ax.set_title("%s.pt：均值 %+.2f%%，5 seed 里 %d 个更低，配对 t p=%.4f，Wilcoxon p=%.4f"
                         % ("best" if kind == "best" else "last",
                            float(row["delta_pct_mean"]), better,
                            float(row["t_p"]), float(row["wilcoxon_p"])), fontsize=10)
        ax.set_xlim(-0.45, 1.45)
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["E120\n4 通道基线", "S8-full\nDH-CA"], fontsize=10)
        ax.margins(y=0.22)
    axes[0].set_ylabel("NME（越小越好）")
    fig.suptitle("5 个 seed 的配对对比：同一 seed 的两点连线向下 = S8 更好",
                 fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(OUT / "s8-5seed.png", dpi=130)
    plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    setup_font()
    stem, hole = pick_frame()
    print("挑中帧 %s（洞 %.2f%%）" % (stem, hole * 100))
    fig_five(stem)
    print("  出图 ch4-five.png")
    fig_seven(stem)
    print("  出图 ch4-seven.png")
    fig_fuse(stem)
    print("  出图 fuse-how.png")
    fig_split_samples()
    print("  出图 split-samples.png")
    fig_hist()
    print("  出图 ch4-hist.png")
    fig_base()
    print("  出图 base-three.png")
    fig_candidates()
    print("  出图 candidates.png")
    fig_cross()
    print("  出图 cross-eval.png")
    fig_surgery()
    print("  出图 surgery.png")
    fig_s7()
    print("  出图 s7-vs-e120.png")
    fig_s8()
    print("  出图 s8-vs-e120.png")
    fig_s8_ablation()
    print("  出图 s8-ablation.png")
    fig_s8_5seed()
    print("  出图 s8-5seed.png（5 seed 没凑齐时自动跳过）")
    for p in sorted(OUT.glob("*.png")):
        print("  %-24s %8d 字节" % (p.name, p.stat().st_size))


if __name__ == "__main__":
    sys.exit(main())
