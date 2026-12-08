r"""S7（HMA-DDF，5 通道）专用评测脚本。

为什么不能用 test_all.py：
    S7 的第 0 层被 HMAStemWrapper 包住，它把外部 5 通道 [B,G,R,real_d,fused_d]
    在 forward 里转成 4 通道 [B,G,R,d_eff] 再送进原版 conv0。所以 checkpoint 里
    `model[0].conv.weight.shape[1]` 仍然是 4 —— test_all.py 会把它当 4 通道模型，
    只读 hand_r2 的 4 通道图，wrapper 取 x[:,4:5] 时直接索引越界。
    本脚本固定读 5 通道（hand_r2 的 4 通道 + hand_r2_fuse 的深度），其余口径
    （conf=0.05, imgsz=640, IoU>=0.50, NME=像素误差/GT框对角线）与 test_all.py 完全一致。

用法：
    python eval_s7.py --weights <best.pt> --output-dir runs/r2_eval/s7_hmadf_26_s0_best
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

# 关键：让 pickle 能找到 HMAStemWrapper / DepthMaskFusionWrapper
import s7_hma_ddf  # noqa: E402,F401

from ultralytics import YOLO  # noqa: E402

KEYPOINT_COUNT: int = 7
IMAGE_EXTS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg"})


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="S7 HMA-DDF 5 通道评测")
    p.add_argument("--weights", required=True, nargs="+", help="一个或多个 S7 checkpoint .pt")
    p.add_argument("--split", default="test", choices=["test"])
    p.add_argument("--conf", type=float, default=0.05)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--match-iou", type=float, default=0.50)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--gate-stats", action="store_true",
                   help="额外统计测试集洞区 mean(g_hole) 与层 16/19 的 gamma 终值")
    return p.parse_args()


def read_5ch(stem: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """返回 (5通道图 BGR+real_d+fused_d, real_d 原始通道)。"""
    p_real = REAL_IMAGES / split / f"{stem}.png"
    p_fuse = FUSE_IMAGES / split / f"{stem}.png"
    im4 = cv2.imread(str(p_real), cv2.IMREAD_UNCHANGED)
    imf = cv2.imread(str(p_fuse), cv2.IMREAD_UNCHANGED)
    if im4 is None or imf is None:
        raise FileNotFoundError(f"S7 评测读图失败: {p_real} / {p_fuse}")
    if im4.ndim != 3 or im4.shape[2] != 4 or imf.ndim != 3 or imf.shape[2] != 4:
        raise ValueError(f"S7 评测需要两张 4 通道图: {im4.shape} / {imf.shape}")
    real_d = im4[:, :, 3]
    fused_d = imf[:, :, 3]
    img5 = np.dstack([im4[:, :, 0], im4[:, :, 1], im4[:, :, 2], real_d, fused_d])
    return img5.astype(np.uint8), real_d


def infer_np(model: YOLO, img5: np.ndarray, conf: float, imgsz: int):
    """对 5 通道 numpy 图推理，返回 result（单元自检⑤也会调）。"""
    if img5.ndim != 3 or img5.shape[2] != 5:
        raise ValueError(f"S7 推理需要 (H,W,5) 图，收到 {img5.shape}")
    return ev.run_pose_model(model, img5, conf, imgsz)


def collect_gate_stats(model: YOLO, stems: list[str], split: str,
                       conf: float, imgsz: int) -> dict[str, Any]:
    """跑一遍测试集，读门控与 gamma 终值（架构师指定的打印项）。"""
    # predictor 里跑的是它自己那份 AutoBackend，不是 model.model —— 必须顺着 predictor 取，
    # 否则读到的 _last_g_hole 永远是 None（本次单元测试踩过）。
    def impl_of(m: YOLO):
        pred = getattr(m, "predictor", None)
        inner = getattr(getattr(pred, "model", None), "model", None)
        return inner if inner is not None else m.model

    gholes: list[float] = []
    for stem in stems:
        img5, real_d = read_5ch(stem, split)
        infer_np(model, img5, conf, imgsz)            # forward 后 _last_g_hole 被填
        gh = impl_of(model).model[0]._last_g_hole
        if gh is None:
            continue
        gh = gh.detach().cpu().numpy().squeeze()
        hole = (real_d == 0).astype(np.uint8)
        if hole.shape != gh.shape:
            hole = cv2.resize(hole, (gh.shape[1], gh.shape[0]), interpolation=cv2.INTER_NEAREST)
        mask = hole.astype(bool)
        if mask.sum() > 0:
            gholes.append(float(gh[mask].mean()))

    def _gamma(idx: int) -> dict[str, float]:
        g = impl_of(model).model[idx].gamma.detach().cpu().numpy()
        return {"mean": float(g.mean()), "absmax": float(np.abs(g).max())}

    return {
        "mean_g_hole_in_holes": float(np.mean(gholes)) if gholes else None,
        "n_frames_with_holes": len(gholes),
        "gamma16": _gamma(16),
        "gamma19": _gamma(19),
    }


def mean_of(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.mean(clean)) if clean else None


def main() -> None:
    args = parse_args()
    if ultralytics.__version__ != _LOCKED_VERSION:
        raise RuntimeError(f"ultralytics 被换掉: {_LOCKED_VERSION} -> {ultralytics.__version__}")

    out_dir = Path(args.output_dir)
    stems = sorted(
        p.stem for p in (REAL_IMAGES / args.split).iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        and (LABELS / args.split / f"{p.stem}.txt").is_file()
        and (FUSE_IMAGES / args.split / f"{p.stem}.png").is_file()
    )
    print(f"S7 评测: {len(stems)} 张, conf={args.conf}, imgsz={args.imgsz}, IoU>={args.match_iou}")

    models: list[dict[str, Any]] = []
    for w in args.weights:
        wp = Path(w)
        model = YOLO(str(wp), task="pose")
        head = type(model.model.model[-1]).__name__
        models.append({"name": wp.stem, "path": wp, "model": model, "head": head})
        print(f"已加载: {wp.name}  head={head}")

    rows: list[dict[str, Any]] = []
    gate_stats: dict[str, Any] = {}
    for index, stem in enumerate(stems, start=1):
        label_path = LABELS / args.split / f"{stem}.txt"
        img5, _ = read_5ch(stem, args.split)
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

    if args.gate_stats:
        for item in models:
            gate_stats[item["name"]] = collect_gate_stats(
                item["model"], stems, args.split, args.conf, args.imgsz)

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
            "eval": "eval_s7.py",
            "dataset": "hand_r2 + hand_r2_fuse (5ch online)",
            "split": args.split,
            "conf": args.conf,
            "imgsz": args.imgsz,
            "match_iou": args.match_iou,
            "ultralytics": ultralytics.__version__,
            "channels": 5,
            "total_images": len(rows),
            "weights": [str(i["path"]) for i in models],
            "gate_stats": gate_stats,
        }, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== S7 评测汇总 ===")
    for e in summary:
        nme_text = "-" if e["nme"] is None else f"{e['nme']:.6f}"
        print(f"{e['model']:28s} {e['matched']:>4d}/{e['total']:<5d} "
              f"NME={nme_text:>10s}  avg_ms={e['avg_ms']:.2f}")
    if gate_stats:
        print("\n=== 门控 / gamma 终值 ===")
        for name, g in gate_stats.items():
            print(f"{name}: mean_g_hole={g['mean_g_hole_in_holes']} "
                  f"(n={g['n_frames_with_holes']}), "
                  f"gamma16 mean={g['gamma16']['mean']:.6f} absmax={g['gamma16']['absmax']:.6f}, "
                  f"gamma19 mean={g['gamma19']['mean']:.6f} absmax={g['gamma19']['absmax']:.6f}")
    print(f"\n结果文件:\n  {out_dir / 'per_image.csv'}\n  {out_dir / 'summary.csv'}\n  {out_dir / 'run_config.json'}")


if __name__ == "__main__":
    main()
