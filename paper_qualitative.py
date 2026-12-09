r"""论文定性对比图：同一张图，E120（4 通道）与 S8-full（5 通道）的 7 点预测对照。

选图规则（全部读已封板 CSV，不重训不重评）：
    1. 取同一个 seed 的 E120 best.pt 与 S8-full best.pt 的 per_image.csv 对齐；
    2. 先筛掉「S8 在 NME 或 K3 上没变好」的图；
    3. 剩下的按三项等权名次相加（洞率排名 + E120 的 K3 误差排名 + K3 改善排名）取前 N 张，
       也就是「洞多、E120 在手臂侧那个点上错得离谱、S8 又确实修回来了」。
    4. 画图时重新跑一次前向拿预测坐标（CSV 里只有误差，没有坐标）。

用法：
    python paper_qualitative.py --seed 1 --top 4
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import eval_s8 as es   # 复用 read_5ch / infer_np（含 s8_dh_ca 的 pickle 支持与 5 通道读图）
import render_r2_figures as rf

REPO: Path = Path(__file__).resolve().parent
EVAL: Path = REPO / "runs" / "r2_eval"
FIGURES: Path = REPO / "docs" / "figures-r2"

# 7 个关键点的语义（s1 体系，全套数据集通用；出处：hand_r2/README.md「7 个点的语义」）
KP_NAMES = ["K0 虎口(V口)", "K1 食指指尖", "K2 食指根关节", "K3 手臂侧",
            "K4 无名指根", "K5 小指根", "K6 无名指根(靠小指侧)"]

# 手背关键点的连线（只画语义上讲得通的骨架，不按编号硬连）
SKELETON = [(0, 2), (2, 1), (2, 3), (3, 4), (4, 5), (5, 6)]


def read_per_image(path: Path, prefix: str) -> dict[str, dict]:
    """读一份 per_image.csv，返回 {图片名: {matched, nme, k3_px, ...}}。"""
    rows: dict[str, dict] = {}
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows[row["image"]] = {
                # matched 列在老台账里写的是 True/False 字符串，新的是 0/1
                "matched": str(row[f"{prefix}_matched"]).strip().lower() in ("1", "true", "yes"),
                "nme": float(row[f"{prefix}_nme"]),
                "k3_px": float(row[f"{prefix}_k3_px"]),
            }
    return rows


def hole_pct(stem: str, split: str) -> float:
    """读 4 通道 png 的第 4 层，算这一帧的洞占比（洞 = 深度值 0）。"""
    p = es.REAL_IMAGES / split / f"{stem}.png"
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(f"读图失败: {p}")
    depth = im[:, :, 3]
    return float((depth == 0).sum()) / float(depth.size)


def pick_images(seed: int, top: int, split: str = "test") -> list[dict]:
    """按名次和选出代表图，返回逐图数据（含洞率与两个模型的单图指标）。"""
    e120 = read_per_image(EVAL / f"e120_26_s{seed}" / "per_image.csv", "best")
    s8 = read_per_image(EVAL / f"s8_dhca_26_s{seed}_best" / "per_image.csv", "best")

    cands: list[dict] = []
    for stem in sorted(set(e120) & set(s8)):
        a, b = e120[stem], s8[stem]
        if not a["matched"] or not b["matched"]:
            continue
        d_nme = a["nme"] - b["nme"]
        d_k3 = a["k3_px"] - b["k3_px"]
        if d_nme <= 0 or d_k3 <= 0:
            continue
        cands.append({
            "image": stem,
            "hole_pct": hole_pct(stem, split),
            "e120_nme": a["nme"], "s8_nme": b["nme"],
            "e120_k3_px": a["k3_px"], "s8_k3_px": b["k3_px"],
            "k3_gain_px": d_k3,
            "k3_gain_pct": d_k3 / a["k3_px"] * 100.0,
            "nme_gain_pct": d_nme / a["nme"] * 100.0,
        })
    if len(cands) < top:
        raise RuntimeError(f"候选图只有 {len(cands)} 张，不够挑 {top} 张")

    # 三项等权名次相加：洞率越大越好，E120 的 K3 误差越大越好，K3 改善越多越好
    def rank(key: str, reverse: bool) -> dict[str, int]:
        order = sorted(cands, key=lambda c: c[key], reverse=reverse)
        return {c["image"]: i for i, c in enumerate(order)}

    r_hole = rank("hole_pct", True)
    r_hard = rank("e120_k3_px", True)
    r_gain = rank("k3_gain_px", True)
    for c in cands:
        c["score"] = r_hole[c["image"]] + r_hard[c["image"]] + r_gain[c["image"]]
    cands.sort(key=lambda c: c["score"])
    return cands[:top]


def draw_panel(ax, img_rgb: np.ndarray, gt: dict, pred: dict | None, title: str,
               color: str, show_gt_label: bool) -> None:
    """画一列：底图 + GT 骨架 + （可选）预测点与误差连线。"""
    ax.imshow(img_rgb)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color(color); s.set_linewidth(2.0)

    gk = [(float(p[0]), float(p[1])) for p in gt["keypoints"]]
    for i, j in SKELETON:
        ax.plot([gk[i][0], gk[j][0]], [gk[i][1], gk[j][1]],
                color="#1f77b4", lw=2.0, alpha=0.9, zorder=3)
    for i, (x, y) in enumerate(gk):
        size = 210 if i == 3 else 90
        ax.scatter([x], [y], s=size, facecolors="none", edgecolors="#1f77b4",
                   linewidths=2.4, zorder=4)
    if show_gt_label:
        # 只标 K3（手臂侧）这一个点，7 个点全标会糊成一片
        x3, y3 = gk[3]
        ax.text(x3 - 205, y3 - 78, "GT K3(手臂侧)", color="#1f77b4", fontsize=10,
                fontweight="bold", zorder=6,
                bbox=dict(fc="white", ec="#1f77b4", alpha=0.85, pad=1.2))

    if pred is not None:
        pk = [(float(p[0]), float(p[1])) for p in pred["keypoints"]]
        errs = [float(np.hypot(pk[i][0] - gk[i][0], pk[i][1] - gk[i][1])) for i in range(7)]
        for i in range(7):
            ax.plot([gk[i][0], pk[i][0]], [gk[i][1], pk[i][1]],
                    color="#d62728", lw=2.2, alpha=0.95, zorder=5)
        for i, (x, y) in enumerate(pk):
            size = 210 if i == 3 else 90
            ax.scatter([x], [y], s=size, marker="^", color="#ff7f0e",
                       edgecolors="black", linewidths=0.8, zorder=6)
        x3, y3 = pk[3]
        ax.annotate(f"K3 误差 {errs[3]:.0f} px",
                    xy=(x3, y3), xytext=(x3 + 60, y3 + 55), fontsize=11,
                    fontweight="bold", color="#7f0000", zorder=7,
                    bbox=dict(fc="#ffe08a", ec="#7f0000", alpha=0.95, boxstyle="round,pad=0.25"),
                    arrowprops=dict(arrowstyle="->", color="#7f0000", lw=2.0))
    ax.set_title(title, fontsize=11, pad=4)


def depth_panel(ax, stem: str, split: str, hole: float, title: str) -> None:
    """画左列：真实深度（turbo 配色）并把洞标红。"""
    p = es.REAL_IMAGES / split / f"{stem}.png"
    im = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    depth = im[:, :, 3].astype(np.float32)
    # 与训练编码一致的可视化区间：1100~1850mm 映射 1~254，0 是洞、255 是饱和
    norm = np.clip((depth - 1100.0) / 750.0, 0.0, 1.0)
    heat = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    out = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)
    hole_mask = depth == 0
    out[hole_mask] = np.array([235.0, 30.0, 30.0])
    ax.imshow(np.clip(out, 0, 255).astype(np.uint8))
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#444444"); s.set_linewidth(2.0)
    ax.set_title(f"{title}\n真实深度(turbo，1100~1850mm) ｜ 红=洞 {hole * 100:.1f}%", fontsize=11, pad=4)


def main() -> None:
    ap = argparse.ArgumentParser(description="论文定性对比图（E120 vs S8-full）")
    ap.add_argument("--seed", type=int, default=1, help="用哪个 seed 的 best.pt（E120/S8 同 seed）")
    ap.add_argument("--top", type=int, default=4, help="选几张图")
    ap.add_argument("--split", default="test", help="split 名（默认 test = s5 换人 89 帧）")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--match-iou", type=float, default=0.50)
    ap.add_argument("--weights-e120", default=None, help="E120 权重，默认取 train_weight/yolo26n_e120_s{seed}.pt")
    ap.add_argument("--weights-s8", default=None, help="S8 权重，默认取 s8 训练目录里的 best.pt")
    args = ap.parse_args()

    rf.setup_font()
    train_root = Path("H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2")
    we = Path(args.weights_e120) if args.weights_e120 else train_root / f"e120_26_s{args.seed}" / "weights" / "best.pt"
    ws = Path(args.weights_s8) if args.weights_s8 else train_root / f"s8_dhca_26_s{args.seed}" / "weights" / "best.pt"
    for p in (we, ws):
        if not p.exists():
            raise FileNotFoundError(f"权重不存在: {p}")

    picks = pick_images(args.seed, args.top, args.split)
    print(f"挑出 {len(picks)} 张（seed={args.seed}）：")
    for c in picks:
        print(f"  {c['image']:26s} 洞 {c['hole_pct']*100:5.1f}%  "
              f"NME {c['e120_nme']:.6f}→{c['s8_nme']:.6f} ({c['nme_gain_pct']:+.1f}%)  "
              f"K3 {c['e120_k3_px']:7.2f}→{c['s8_k3_px']:7.2f} px ({c['k3_gain_pct']:+.1f}%)")

    from ultralytics import YOLO
    m120 = YOLO(str(we), task="pose")
    m8 = YOLO(str(ws), task="pose")

    n = len(picks)
    fig = plt.figure(figsize=(13.5, 4.15 * n + 1.15), dpi=200)
    gs = fig.add_gridspec(n, 3, hspace=0.16, wspace=0.03,
                          left=0.012, right=0.988, top=1 - 0.95 / (4.15 * n + 1.15), bottom=0.005)
    fig.suptitle(f"论文定性对比：同一张测试图，E120（4 通道）vs S8-full（5 通道，DH-CA）\n"
                 f"seed = {args.seed} 的 best.pt ｜ s5 换人测试集 ｜ 橙三角 = 预测点，蓝圈 = GT，红线 = 逐点误差",
                 fontsize=13, fontweight="bold", y=1 - 0.35 / (4.15 * n + 1.15))

    for r, c in enumerate(picks):
        stem = c["image"]
        img5, _ = es.read_5ch(stem, args.split)
        img_rgb = cv2.cvtColor(img5[:, :, :3], cv2.COLOR_BGR2RGB)
        h, w = img_rgb.shape[:2]
        gt = es.ev.load_pose_label(es.LABELS / args.split / f"{stem}.txt", w, h)
        # E120 是 4 通道模型，只喂前 4 路；S8 是 5 通道，走 es.infer_np
        img4 = np.ascontiguousarray(img5[:, :, :4])
        pred120 = es.ev.find_best_prediction(es.ev.run_pose_model(m120, img4, args.conf, args.imgsz),
                                             gt["box"], args.match_iou)
        pred8 = es.ev.find_best_prediction(es.infer_np(m8, img5, args.conf, args.imgsz),
                                           gt["box"], args.match_iou)

        left = fig.add_subplot(gs[r, 0])
        depth_panel(left, stem, args.split, c["hole_pct"],
                    f"{stem}（第 {r + 1} 张难图）")
        draw_panel(fig.add_subplot(gs[r, 1]), img_rgb, gt, pred120,
                   f"E120：NME {c['e120_nme']:.4f}，K3(手臂侧) {c['e120_k3_px']:.0f} px",
                   "#888888", show_gt_label=True)
        draw_panel(fig.add_subplot(gs[r, 2]), img_rgb, gt, pred8,
                   f"S8-full：NME {c['s8_nme']:.4f}，K3 {c['s8_k3_px']:.0f} px "
                   f"（{c['k3_gain_pct']:+.0f}%）",
                   "#2ca02c", show_gt_label=False)

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "qualitative_e120_vs_s8.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"\n出图 {out}  {out.stat().st_size} B")

    csv_out = EVAL / "qualitative_picks.csv"
    cols = ["image", "seed", "hole_pct", "e120_nme", "s8_nme", "nme_gain_pct",
            "e120_k3_px", "s8_k3_px", "k3_gain_px", "k3_gain_pct", "score"]
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        for c in picks:
            wr.writerow({**c, "seed": args.seed})
    print(f"落盘 {csv_out}  {csv_out.stat().st_size} B")


if __name__ == "__main__":
    main()
