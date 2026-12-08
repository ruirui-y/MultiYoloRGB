r"""S8 坐标注意力图只读体检（第 5 轮任务 1，不训练、不改权重）。

为什么要做：
    S8 的 alpha 终值仍贴初值（0.25·tanh(alpha) 全在 0.0202~0.0301），说明"调制强度"
    没学起来。但强度小不等于空间图是常数 —— 只要 a_h / a_w 在空间上有结构，
    调制就在按位置起作用。所以这里直接量 a_h / a_w / scale 的空间分布：
        均值 ≈ 0.5 且空间标准差 ≈ 0 → 退化成常数，等于没做事
        空间标准差明显 > 0        → 学到了非均匀的 X/Y 注意力图

做法（只读）：
    对每个 seed 的 best.pt，先在 1 张图上预热一次（让 ultralytics 建好 predictor，
    真正跑前向的是 predictor 里那份模型副本），再把 predictor 里层 16/19 的
    `_attention` 换成带记账的版本，然后按 eval_s8.py 同一口径跑完 s5 的 89 张测试图。

用法：
    .venv\Scripts\python.exe s8_map_stats.py
    .venv\Scripts\python.exe s8_map_stats.py --prefix s8_open_26 --out runs/r2_eval/s8_open_stats.csv
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent
sys.stdout.reconfigure(encoding="utf-8")

import eval_s8 as e  # noqa: E402  复用 read_5ch / infer_np / 路径常量
from ultralytics import YOLO  # noqa: E402

TRAIN_ROOT = Path("H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2")
OUT_CSV = REPO / "runs" / "r2_eval" / "s8_map_stats.csv"
LAYERS = (16, 19)
SEEDS = (0, 1, 2)


def parse_args():
    p = argparse.ArgumentParser(description="S8 注意力图只读体检")
    p.add_argument("--prefix", default="s8_dhca_26",
                   help="权重目录前缀，默认 s8_dhca_26（full）；open 消融用 s8_open_26")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--out", default=str(OUT_CSV))
    return p.parse_args()


def impl_of(model: YOLO):
    """取真正在跑前向的那份模型（predictor 里的是副本）。"""
    pred = getattr(model, "predictor", None)
    inner = getattr(getattr(pred, "model", None), "model", None)
    return inner if inner is not None else model.model


def make_recorder(orig, store):
    """把 layer._attention 换成记账版：算完顺便把 a_h / a_w / scale 的统计量存下来。"""

    def recorder(out, prior):
        a_h, a_w, scale = orig(out, prior)
        with_np = lambda t: t.detach().float().cpu().numpy()  # noqa: E731
        h = with_np(a_h)      # (B,C,H,1)
        w = with_np(a_w)      # (B,C,1,W)
        s = with_np(scale)    # (B,C,H,W)
        store.append({
            "ah_mean": float(h.mean()), "ah_std": float(h.std(axis=2).mean()),
            "ah_min": float(h.min()), "ah_max": float(h.max()),
            "aw_mean": float(w.mean()), "aw_std": float(w.std(axis=3).mean()),
            "aw_min": float(w.min()), "aw_max": float(w.max()),
            "scale_mean": float(s.mean()), "scale_std": float(s.std(axis=(2, 3)).mean()),
            "scale_min": float(s.min()), "scale_max": float(s.max()),
        })
        return a_h, a_w, scale

    return recorder


def aggregate(store):
    """跨 89 张图聚合：均值取平均，空间标准差取平均，min/max 取极值。"""
    if not store:
        return None
    keys = store[0].keys()
    out = {}
    for k in keys:
        vals = np.array([r[k] for r in store], dtype=np.float64)
        out[k] = float(vals.min()) if k.endswith("_min") else (
            float(vals.max()) if k.endswith("_max") else float(vals.mean()))
    out["n_images"] = len(store)
    return out


def main():
    args = parse_args()
    out_csv = Path(args.out)
    stems = sorted(
        p.stem for p in (e.REAL_IMAGES / "test").iterdir()
        if p.is_file() and p.suffix.lower() in e.IMAGE_EXTS
        and (e.LABELS / "test" / f"{p.stem}.txt").is_file()
        and (e.FUSE_IMAGES / "test" / f"{p.stem}.png").is_file()
    )
    print(f"S8 注意力图体检: {len(stems)} 张测试图, 权重前缀 {args.prefix}, seeds {args.seeds}")
    print("=" * 78)

    rows = []
    for seed in args.seeds:
        wpath = TRAIN_ROOT / f"{args.prefix}_s{seed}" / "weights" / "best.pt"
        if not wpath.is_file():
            print(f"[跳过] 找不到权重 {wpath}")
            continue
        model = YOLO(str(wpath), task="pose")

        # 预热：必须先跑一次，predictor 才存在（体检要摸到真正跑前向的那份模型）
        img5, _ = e.read_5ch(stems[0], "test")
        e.infer_np(model, img5, 0.05, 640)
        impl = impl_of(model)

        stores = {}
        for idx in LAYERS:
            layer = impl.model[idx]
            if not hasattr(layer, "_attention"):
                print(f"[跳过] 层 {idx} 不是 S8 结构（没有 _attention）")
                continue
            store = []
            layer._attention = make_recorder(layer._attention, store)
            stores[idx] = store

        for i, stem in enumerate(stems, start=1):
            img5, _ = e.read_5ch(stem, "test")
            e.infer_np(model, img5, 0.05, 640)
            if i % 30 == 0:
                print(f"  seed{seed} 进度 {i}/{len(stems)}", flush=True)

        for idx, store in stores.items():
            agg = aggregate(store)
            if agg is None:
                continue
            layer = impl.model[idx]
            alpha = layer.alpha.detach().float()
            row = {"seed": seed, "weights": wpath.name, "layer": idx,
                   "feat_ch": int(layer.alpha.shape[1]),
                   "amp": float(getattr(layer, "s8_amp", 0.25)),
                   "tanh_alpha_mean": float(torch.tanh(alpha).mean()),
                   "tanh_alpha_min": float(torch.tanh(alpha).min()),
                   "tanh_alpha_max": float(torch.tanh(alpha).max()),
                   "tanh_alpha_absmax": float(torch.tanh(alpha).abs().max())}
            row.update(agg)
            rows.append(row)
            print(f"seed{seed} 层{idx}(C={row['feat_ch']}) "
                  f"a_h mean={agg['ah_mean']:.6f} 空间std={agg['ah_std']:.6f} "
                  f"[{agg['ah_min']:.4f},{agg['ah_max']:.4f}] | "
                  f"a_w mean={agg['aw_mean']:.6f} 空间std={agg['aw_std']:.6f} "
                  f"[{agg['aw_min']:.4f},{agg['aw_max']:.4f}] | "
                  f"scale mean={agg['scale_mean']:.6f} 空间std={agg['scale_std']:.6f} "
                  f"[{agg['scale_min']:.4f},{agg['scale_max']:.4f}] | "
                  f"tanh(alpha) {row['tanh_alpha_min']:.6f}~{row['tanh_alpha_max']:.6f} "
                  f"(amp={row['amp']})")

    if not rows:
        raise SystemExit("没有采到任何统计量")

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fields = ["seed", "weights", "layer", "feat_ch", "amp",
              "tanh_alpha_mean", "tanh_alpha_min", "tanh_alpha_max", "tanh_alpha_absmax",
              "ah_mean", "ah_std", "ah_min", "ah_max",
              "aw_mean", "aw_std", "aw_min", "aw_max",
              "scale_mean", "scale_std", "scale_min", "scale_max", "n_images"]
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print("=" * 78)
    print("判据：a_h/a_w 均值 ≈ 0.5 且空间 std ≈ 0 → 退化成常数；空间 std 明显 > 0 → 学到空间结构")
    print(f"结果文件: {out_csv}")


if __name__ == "__main__":
    main()
