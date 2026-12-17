r"""S8（DH-CA，5 通道）专用评测脚本。

为什么不能用 test_all.py：
    S8 的第 0 层被 CleanStemCacheWrapper 包住，它把外部 5 通道
    [B,G,R,real_d,fused_d] 在 forward 里只取前 4 路送进原版 conv0，
    fused_d 只缓存在属性里当先验。所以 checkpoint 里
    `model[0].conv.weight.shape[1]` 仍然是 4 —— test_all.py 会把它当 4 通道模型，
    只读 hand_r2 的 4 通道图，wrapper 取 x[:,4:5] 时直接索引越界。
    本脚本固定读 5 通道（hand_r2 的 4 通道 + hand_r2_fuse 的深度），其余口径
    （conf=0.05, imgsz=640, IoU>=0.50, NME=像素误差/GT框对角线）与 test_all.py 完全一致。

与 eval_s7.py 的差别只有两处：
    1. import s8_dh_ca（让 pickle 找到 CleanStemCacheWrapper / DepthHoleCoordAttnWrapper）
    2. --gate-stats 改成 --attn-stats：打印两层 0.25·tanh(alpha) 的均值/最小/最大/绝对最大

用法：
    python eval_s8.py --weights <best.pt> --output-dir runs/r2_eval/s8_dhca_26_s0_best
"""

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_HERE: Path = Path(__file__).resolve()
_REPO: Path = _HERE.parent
_SIBLING: Path = _REPO.parent / "yolov8_rgbd_detection"
_EVAL_SCRIPT: Path = _SIBLING / "YJJ_Pose_Scripts" / "04_eval" / "eval_rgb_vs_rgbd_nme.py"
_DATASETS: Path = _SIBLING.parent / "Resource" / "hand_back" / "datasets"
REAL_IMAGES: Path = _DATASETS / "hand_r2" / "rgbd" / "images"
FUSE_IMAGES: Path = _DATASETS / "hand_r2_fuse" / "rgbd" / "images"
LABELS: Path = _DATASETS / "hand_r2" / "rgb" / "labels"

# 先剥离第一阶段仓库根（含 vendored ultralytics 8.3.176），必须用 8.4.x
_SIBLING_NORM: str = os.path.normcase(os.path.abspath(str(_SIBLING)))
sys.path[:] = [
    e for e in sys.path
    if e and os.path.normcase(os.path.abspath(e)) != _SIBLING_NORM
]

import ultralytics  # noqa: E402

_LOCKED_VERSION: str = ultralytics.__version__

sys.path.insert(0, str(_EVAL_SCRIPT.parent))
import eval_rgb_vs_rgbd_nme as ev  # noqa: E402

while _SIBLING_NORM in [os.path.normcase(os.path.abspath(p)) for p in sys.path if p]:
    for index, entry in enumerate(sys.path):
        if entry and os.path.normcase(os.path.abspath(entry)) == _SIBLING_NORM:
            del sys.path[index]
            break

# 关键：让 pickle 能找到 CleanStemCacheWrapper / DepthHoleCoordAttnWrapper
import s8_dh_ca  # noqa: E402,F401
import s8_generic  # noqa: E402,F401  # 第 10 轮：v8/v11 的 S8 权重也走这个评测口

from ultralytics import YOLO  # noqa: E402

KEYPOINT_COUNT: int = 7
IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg"})


def apply_roots(real_images=None, gen_images=None, labels_root=None, kpt=None) -> None:
    """换数据集的根目录与关键点数（第 12 轮手心要用）。

    默认不传就还是 hand_r2 的老路径、7 个关键点，手背的历史调用逐位不变。
    手心：--real-images palm_dataset/rgbd/images --gen-images palm_dataset_gen/rgbd/images
          --labels-root palm_dataset/rgbd/labels --kpt 6
    """
    global REAL_IMAGES, FUSE_IMAGES, LABELS, KEYPOINT_COUNT
    if real_images:
        REAL_IMAGES = Path(real_images)
    if gen_images:
        FUSE_IMAGES = Path(gen_images)
    if labels_root:
        LABELS = Path(labels_root)
    if kpt:
        KEYPOINT_COUNT = int(kpt)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S8 DH-CA 5 通道评测")
    p.add_argument("--weights", required=True, nargs="+", help="一个或多个 S8 checkpoint .pt")
    p.add_argument("--split", default="test", choices=["val", "test"])
    p.add_argument("--expected-count", type=int)
    p.add_argument("--expect-mode", choices=["full", "nogen"])
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--match-iou", type=float, default=0.50)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--attn-stats", action="store_true",
                   help="额外统计层 16/19 的 0.25*tanh(alpha) 终值（确认注意力在工作）")
    # 可切换实采图、第五路深度图和标签根目录；不传时沿用手背默认数据。
    p.add_argument("--real-images", default=None, help="实采 4 通道图根目录（默认 hand_r2）")
    p.add_argument("--gen-images", default=None, help="生成深度 4 通道图根目录（默认 hand_r2_fuse）")
    p.add_argument("--labels-root", default=None, help="标签根目录（默认 hand_r2/rgb/labels）")
    p.add_argument("--kpt", type=int, default=None, help="关键点数（手背 7，手心 6）")
    p.add_argument("--zero-real", action="store_true",
                   help="推理期把实采深度通道置零（敏感度检查：模型到底读不读这一路）")
    p.add_argument("--zero-gen", action="store_true",
                   help="推理期把生成深度通道置零（敏感度检查）")
    return p.parse_args()


def paired_stems(real, extra, labels, split, expected=None):
    """按文件名核对三份名单，避免缺图时分母跟着缩小。"""
    def names(root, suffix):
        return {p.stem for p in (root / split).iterdir() if p.is_file() and p.suffix.lower() == suffix}

    frames = names(real, '.png')
    if not frames or (expected is not None and len(frames) != expected):
        raise ValueError(f'{real}/{split} 帧数 {len(frames)}，期望 {expected or "非空"}')
    for root, suffix in ((extra, '.png'), (labels, '.txt')):
        diff = frames ^ names(root, suffix)
        if diff:
            raise ValueError(f'{root}/{split} 与实采名单不一致 {len(diff)} 项，例 {sorted(diff)[:5]}')
    return sorted(frames)


def read_5ch(stem: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """返回 (5通道图 BGR+real_d+fused_d, real_d 原始通道)。"""
    p_real = REAL_IMAGES / split / f"{stem}.png"
    p_fuse = FUSE_IMAGES / split / f"{stem}.png"
    im4 = cv2.imread(str(p_real), cv2.IMREAD_UNCHANGED)
    imf = cv2.imread(str(p_fuse), cv2.IMREAD_UNCHANGED)
    if im4 is None or imf is None:
        raise FileNotFoundError(f"S8 评测读图失败: {p_real} / {p_fuse}")
    if im4.ndim != 3 or im4.shape[2] != 4 or imf.ndim != 3 or imf.shape[2] != 4:
        raise ValueError(f"S8 评测需要两张 4 通道图: {im4.shape} / {imf.shape}")
    real_d = im4[:, :, 3]
    fused_d = imf[:, :, 3]
    img5 = np.dstack([im4[:, :, 0], im4[:, :, 1], im4[:, :, 2], real_d, fused_d])
    return img5.astype(np.uint8), real_d


def infer_np(model: YOLO, img5: np.ndarray, conf: float, imgsz: int):
    """对 5 通道 numpy 图推理，返回 result（单元自检⑤也会调）。"""
    if img5.ndim != 3 or img5.shape[2] != 5:
        raise ValueError(f"S8 推理需要 (H,W,5) 图，收到 {img5.shape}")
    return ev.run_pose_model(model, img5, conf, imgsz)


def collect_attn_stats(model: YOLO) -> dict[str, Any]:
    """读两层 alpha 终值：0.25·tanh(alpha) 的均值 / 最小 / 最大 / 绝对最大。

    alpha 初值 0.1 → 0.25·tanh(0.1) ≈ 0.024917。若训练后仍贴这个数，
    说明注意力没学起来（与 S6/S7 的"门控停在初值"是同一种病）。
    """
    # predictor 里跑的是它自己那份 AutoBackend，不是 model.model —— 必须顺着 predictor 取
    def impl_of(m: YOLO):
        pred = getattr(m, "predictor", None)
        inner = getattr(getattr(pred, "model", None), "model", None)
        return inner if inner is not None else m.model

    impl = impl_of(model)
    stats: dict[str, Any] = {}
    for idx in (16, 19):
        layer = impl.model[idx]
        if not hasattr(layer, "alpha"):
            stats[f"layer{idx}"] = {"error": "该层没有 alpha（不是 S8 结构）"}
            continue
        scale = (0.25 * torch_tanh(layer.alpha)).detach().cpu().numpy()
        stats[f"layer{idx}"] = {
            "feat_ch": int(layer.alpha.shape[1]),
            "scale_mean": float(scale.mean()),
            "scale_min": float(scale.min()),
            "scale_max": float(scale.max()),
            "scale_absmax": float(np.abs(scale).max()),
            "init_scale": 0.024917,   # 0.25*tanh(0.1)
        }
    return stats


def torch_tanh(t):
    """避免在文件顶部无谓 import torch（pickle 加载时才需要 torch）。"""
    import torch
    return torch.tanh(t)


def mean_of(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.mean(clean)) if clean else None


def main() -> None:
    args = parse_args()
    if ultralytics.__version__ != _LOCKED_VERSION:
        raise RuntimeError(f"ultralytics 被换掉: {_LOCKED_VERSION} -> {ultralytics.__version__}")

    # 第 12 轮：允许把手心那套根目录换进来（默认仍是 hand_r2 / 7 点）
    apply_roots(args.real_images, args.gen_images, args.labels_root, args.kpt)
    if args.zero_real or args.zero_gen:
        print(f"敏感度检查模式：zero_real={args.zero_real}  zero_gen={args.zero_gen}"
              f"（只影响推理输入，权重不变）")

    out_dir = Path(args.output_dir)
    stems = paired_stems(REAL_IMAGES, FUSE_IMAGES, LABELS, args.split, args.expected_count)
    if len({Path(w).stem for w in args.weights}) != len(args.weights):
        raise ValueError('权重同名会覆盖逐图列，请分目录分别评测')
    print(f"S8 评测: {len(stems)} 张, conf={args.conf}, imgsz={args.imgsz}, IoU>={args.match_iou}")

    models: list[dict[str, Any]] = []
    for w in args.weights:
        wp = Path(w)
        model = YOLO(str(wp), task="pose")
        if args.expect_mode:
            layers = model.model.model
            types = {0: s8_dh_ca.CleanStemCacheWrapper, 16: s8_dh_ca.DepthHoleCoordAttnWrapper,
                     19: s8_dh_ca.DepthHoleCoordAttnWrapper}
            if any(not isinstance(layers[i], cls) or getattr(layers[i], 's8_mode', 'full') != args.expect_mode
                   for i, cls in types.items()):
                raise ValueError(f'{wp} 与预期 S8 模式 {args.expect_mode} 不符')
        head = type(model.model.model[-1]).__name__
        models.append({"name": wp.stem, "path": wp, "model": model, "head": head})
        print(f"已加载: {wp.name}  head={head}")

    rows: list[dict[str, Any]] = []
    for index, stem in enumerate(stems, start=1):
        label_path = LABELS / args.split / f"{stem}.txt"
        img5, _ = read_5ch(stem, args.split)
        if args.zero_real or args.zero_gen:
            # 敏感度检查：把某一路深度在推理期抹掉，看 NME 动不动。
            # 动了 = 模型确实在读这一路；基本不动 = 这一路在空转（第一轮手心 4 通道的病灶）。
            img5 = img5.copy()
            if args.zero_real:
                img5[:, :, 3] = 0
            if args.zero_gen:
                img5[:, :, 4] = 0
        h, w = img5.shape[:2]
        gt = ev.load_pose_label(label_path, w, h)
        row: dict[str, Any] = {"image": stem}
        for item in models:
            name = item["name"]
            started = time.perf_counter()
            result = infer_np(item["model"], img5, args.conf, args.imgsz)
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            pred = ev.find_best_prediction(result, gt["box"], args.match_iou)
            row[f"{name}_matched"] = bool(pred["matched"])
            row[f"{name}_iou"] = round(float(pred["iou"]), 6)
            row[f"{name}_ms"] = round(elapsed_ms, 2)
            if not pred["matched"]:
                row[f"{name}_nme"] = None
                for k in range(KEYPOINT_COUNT):
                    row[f"{name}_k{k}_px"] = None
                continue
            nme_result = ev.calculate_nme(gt["box"], gt["keypoints"], pred["keypoints"])
            row[f"{name}_nme"] = float(nme_result["nme"])
            px = ev.extract_keypoint_pixel_errors(nme_result, KEYPOINT_COUNT)
            for k, value in enumerate(px):
                row[f"{name}_k{k}_px"] = None if value is None else round(float(value), 4)
        rows.append(row)
        if index % 20 == 0 or index == len(stems):
            print(f"  进度 {index}/{len(stems)}", flush=True)

    attn_stats: dict[str, Any] = {}
    if args.attn_stats:
        for item in models:
            attn_stats[item["name"]] = collect_attn_stats(item["model"])

    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["image"]
    for item in models:
        n = item["name"]
        fields += [f"{n}_matched", f"{n}_iou", f"{n}_ms", f"{n}_nme"]
        fields += [f"{n}_k{k}_px" for k in range(KEYPOINT_COUNT)]
    with (out_dir / "per_image.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    summary: list[dict[str, Any]] = []
    for item in models:
        n = item["name"]
        entry: dict[str, Any] = {
            "model": n,
            "channels": 5,
            "head": item["head"],
            "matched": sum(1 for r in rows if r[f"{n}_matched"]),
            "total": len(rows),
            "match_rate": sum(1 for r in rows if r[f"{n}_matched"]) / len(rows) if rows else 0,
            "nme": mean_of([r[f"{n}_nme"] for r in rows]),
            "avg_ms": mean_of([r[f"{n}_ms"] for r in rows]),
        }
        for k in range(KEYPOINT_COUNT):
            entry[f"k{k}_px"] = mean_of([r[f"{n}_k{k}_px"] for r in rows])
        summary.append(entry)

    sum_fields = (["model", "channels", "head", "matched", "total", "match_rate", "nme", "avg_ms"]
                  + [f"k{k}_px" for k in range(KEYPOINT_COUNT)])
    with (out_dir / "summary.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sum_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(summary)

    (out_dir / "run_config.json").write_text(
        json.dumps({
            "eval": "eval_s8.py",
            "dataset": f"{REAL_IMAGES.parent.parent.name} + {FUSE_IMAGES.parent.parent.name} (5ch online)",
            "real_images": str(REAL_IMAGES.resolve()), "gen_images": str(FUSE_IMAGES.resolve()),
            "labels_root": str(LABELS.resolve()), "kpt": KEYPOINT_COUNT,
            "zero_real": args.zero_real, "zero_gen": args.zero_gen, "expected_mode": args.expect_mode,
            "split": args.split,
            "expected_count": args.expected_count,
            "conf": args.conf,
            "imgsz": args.imgsz,
            "match_iou": args.match_iou,
            "ultralytics": ultralytics.__version__,
            "channels": 5,
            "total_images": len(rows),
            "weights": [str(i["path"]) for i in models],
            "attn_stats": attn_stats,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== S8 评测汇总 ===")
    for e in summary:
        nme_text = "-" if e["nme"] is None else f"{e['nme']:.6f}"
        print(f"{e['model']:28s} {e['matched']:>4d}/{e['total']:<5d} "
              f"NME={nme_text:>10s}  avg_ms={e['avg_ms']:.2f}")
    if attn_stats:
        print("\n=== 注意力强度终值 0.25*tanh(alpha)（初值 0.024917） ===")
        for name, g in attn_stats.items():
            for layer_key in ("layer16", "layer19"):
                s = g[layer_key]
                if "error" in s:
                    print(f"{name} {layer_key}: {s['error']}")
                    continue
                print(f"{name} {layer_key} feat_ch={s['feat_ch']}: "
                      f"mean={s['scale_mean']:.6f} min={s['scale_min']:.6f} "
                      f"max={s['scale_max']:.6f} absmax={s['scale_absmax']:.6f}")
    print(f"\n结果文件:\n  {out_dir / 'per_image.csv'}\n  {out_dir / 'summary.csv'}\n  {out_dir / 'run_config.json'}")


if __name__ == "__main__":
    main()
