r"""S8-full 注意力空间热力图：把层 16(P3) / 层 19(P4) 的闸门图 a_h·a_w 叠回手背原图。

钩子做法（与 s8_map_stats.py 同一套）：
    1. 先跑一张图预热，让 ultralytics 把 predictor 建好（真正跑前向的是它那份模型副本）；
    2. 把层 16/19 的 `_attention` 换成抓图版，把 (B,C,H,1)·(B,C,1,W) 的闸门取出来，
       按通道平均得到一张 (H,W) 空间响应图；
    3. 双线性插值回原图尺寸（1280×720）叠在 RGB 上，旁边并排洞掩码。

选图默认读 paper_qualitative.py 落下的 `runs/r2_eval/qualitative_picks.csv`（同一批难图）。

用法：
    python paper_attn_heatmap.py --seed 1 --top 3
"""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import eval_s8 as es
import render_r2_figures as rf

REPO: Path = Path(__file__).resolve().parent
EVAL: Path = REPO / "runs" / "r2_eval"
FIGURES: Path = REPO / "docs" / "figures-r2"
LAYERS = (16, 19)


def read_picks(top: int) -> list[dict]:
    """读 paper_qualitative.py 选出的代表图（同一批难图，保证两张图讲同一个故事）。"""
    p = EVAL / "qualitative_picks.csv"
    if not p.exists():
        raise FileNotFoundError(f"先跑 paper_qualitative.py 生成 {p}")
    rows: list[dict] = []
    with p.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            rows.append({k: (float(v) if k not in ("image",) else v) for k, v in row.items()})
    return rows[:top]


def impl_of(model):
    """取真正在跑前向的那份模型（predictor 里的是副本）。"""
    pred = getattr(model, "predictor", None)
    inner = getattr(getattr(pred, "model", None), "model", None)
    return inner if inner is not None else model.model


def make_capture(orig, bucket: list) -> object:
    """把 layer._attention 换成抓图版：算完把通道平均后的闸门图存进 bucket。"""

    def capture(out, prior):
        a_h, a_w, scale = orig(out, prior)
        with torch.no_grad():
            gate = (a_h * a_w).detach().float().mean(dim=1)[0]   # (H,W)，通道平均
        bucket.append(gate.cpu().numpy())
        return a_h, a_w, scale

    return capture


def overlay(img_rgb: np.ndarray, gate: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    """把闸门图归一化后按 turbo 叠到 RGB 上（归一化只为看清形状，数值另表给出）。"""
    g = (gate - gate.min()) / max(gate.max() - gate.min(), 1e-9)
    g = cv2.resize(g.astype(np.float32), (img_rgb.shape[1], img_rgb.shape[0]),
                   interpolation=cv2.INTER_LINEAR)
    heat = cv2.applyColorMap((g * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    heat = cv2.cvtColor(heat, cv2.COLOR_BGR2RGB).astype(np.float32)
    out = (1 - alpha) * img_rgb.astype(np.float32) + alpha * heat
    return np.clip(out, 0, 255).astype(np.uint8)


def hole_panel(img_rgb: np.ndarray, real_d: np.ndarray) -> np.ndarray:
    """洞掩码面板：底图压暗，洞涂红。"""
    out = (img_rgb.astype(np.float32) * 0.32)
    out[real_d == 0] = np.array([235.0, 30.0, 30.0])
    return np.clip(out, 0, 255).astype(np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser(description="S8 注意力空间热力图")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--split", default="test")
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--weights-s8", default=None)
    args = ap.parse_args()

    rf.setup_font()
    train_root = Path("H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2")
    ws = Path(args.weights_s8) if args.weights_s8 else train_root / f"s8_dhca_26_s{args.seed}" / "weights" / "best.pt"
    if not ws.exists():
        raise FileNotFoundError(f"S8 权重不存在: {ws}")

    picks = read_picks(args.top)
    from ultralytics import YOLO
    model = YOLO(str(ws), task="pose")

    # 预热一次，predictor 才会存在
    img5, real_d = es.read_5ch(picks[0]["image"], args.split)
    es.infer_np(model, img5, args.conf, args.imgsz)

    buckets: dict[int, list] = {i: [] for i in LAYERS}
    impl = impl_of(model)
    for idx in LAYERS:
        layer = impl.model[idx]
        if not hasattr(layer, "_attention"):
            raise RuntimeError(f"层 {idx} 不是 S8 结构（没有 _attention）")
        layer._attention = make_capture(layer._attention, buckets[idx])

    stats: list[dict] = []
    panels: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, dict]] = []
    for c in picks:
        stem = c["image"]
        img5, real_d = es.read_5ch(stem, args.split)
        img_rgb = cv2.cvtColor(img5[:, :, :3], cv2.COLOR_BGR2RGB)
        es.infer_np(model, img5, args.conf, args.imgsz)
        hole = real_d == 0
        row_stats = {"image": stem, "seed": args.seed, "n_images": len(picks)}
        gates: dict[int, np.ndarray] = {}
        for idx in LAYERS:
            gate = buckets[idx][-1]
            gates[idx] = gate
            # 洞内 / 洞外的平均响应：看模块是不是真的盯着洞（洞掩码插值到该层分辨率）
            m = cv2.resize(hole.astype(np.uint8), (gate.shape[1], gate.shape[0]),
                           interpolation=cv2.INTER_NEAREST).astype(bool)
            g_in = float(gate[m].mean()) if m.any() else float("nan")
            g_out = float(gate[~m].mean()) if (~m).any() else float("nan")
            row_stats.update({
                f"l{idx}_res": f"{gate.shape[0]}x{gate.shape[1]}",
                f"l{idx}_gate_mean": float(gate.mean()),
                f"l{idx}_gate_std": float(gate.std()),
                f"l{idx}_gate_min": float(gate.min()),
                f"l{idx}_gate_max": float(gate.max()),
                f"l{idx}_mean_in_hole": g_in,
                f"l{idx}_mean_out_hole": g_out,
                f"l{idx}_ratio_in_out": g_in / g_out if g_out else float("nan"),
            })
        stats.append(row_stats)
        panels.append((stem, img_rgb, real_d, gates, row_stats))

    n = len(panels)
    fig = plt.figure(figsize=(13.5, 3.35 * n + 1.15), dpi=200)
    gs = fig.add_gridspec(n, 3, hspace=0.13, wspace=0.03,
                          left=0.012, right=0.988, top=1 - 0.95 / (3.35 * n + 1.15), bottom=0.005)
    fig.suptitle(f"S8-full（DH-CA）注意力空间响应：层 16(P3) 与层 19(P4) 的闸门 a_h·a_w 叠回原图\n"
                 f"seed = {args.seed} 的 best.pt ｜ 实测闸门是低频渐变（洞内/洞外 ≈ 0.95），没有沿洞边缘成形 ｜ 逐图 min-max 归一化只为看清形状",
                 fontsize=12, fontweight="bold", y=1 - 0.35 / (3.35 * n + 1.15))

    for r, (stem, img_rgb, real_d, gates, rs) in enumerate(panels):
        ax = fig.add_subplot(gs[r, 0])
        ax.imshow(overlay(img_rgb, gates[16], args.alpha)); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#1f4e79"); s.set_linewidth(2.0)
        ax.set_title(f"{stem}（第 {r + 1} 张）\n层 16 P3 闸门（{rs['l16_res']}，原始 {rs['l16_gate_mean']:.3f}±{rs['l16_gate_std']:.3f}）",
                     fontsize=11, pad=4)

        ax = fig.add_subplot(gs[r, 1])
        ax.imshow(overlay(img_rgb, gates[19], args.alpha)); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#7f3f00"); s.set_linewidth(2.0)
        ax.set_title(f"层 19 P4 闸门（{rs['l19_res']}，原始 {rs['l19_gate_mean']:.3f}±{rs['l19_gate_std']:.3f}）",
                     fontsize=11, pad=4)

        ax = fig.add_subplot(gs[r, 2])
        ax.imshow(hole_panel(img_rgb, real_d)); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color("#444444"); s.set_linewidth(2.0)
        ax.set_title(f"洞掩码（红=真实深度无效，占 {float((real_d == 0).mean()) * 100:.1f}%）\n"
                     f"闸门洞内/洞外 = {rs['l16_ratio_in_out']:.3f}（层 16）", fontsize=11, pad=4)

    FIGURES.mkdir(parents=True, exist_ok=True)
    out = FIGURES / "s8_attn_heatmap.png"
    fig.savefig(out, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"出图 {out}  {out.stat().st_size} B")

    cols = list(stats[0].keys())
    csv_out = EVAL / "s8_attn_heatmap_stats.csv"
    with csv_out.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(stats)
    print(f"落盘 {csv_out}  {csv_out.stat().st_size} B")
    for s in stats:
        print(f"  {s['image']:26s} 层16 {s['l16_res']} 闸门 {s['l16_gate_mean']:.4f}±{s['l16_gate_std']:.4f} "
              f"洞内/洞外 {s['l16_ratio_in_out']:.3f} ｜ 层19 {s['l19_res']} "
              f"{s['l19_gate_mean']:.4f}±{s['l19_gate_std']:.4f} 洞内/洞外 {s['l19_ratio_in_out']:.3f}")


if __name__ == "__main__":
    main()
