r"""第 14 轮排查：中间空洞率下「命中崩塌」是真现象还是脚本 bug。

做法：同一张图、同一权重，分别在 A_0 / A_50 / A_100 三种退化下跑一次，
打印「模型吐了几个框、最高置信度、最高 IoU」，看是「根本没框」还是「框错了」。
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO.parent / "yolov8_rgbd_detection" / "YJJ_Pose_Scripts" / "04_eval"))

import eval_s8 as E8                     # noqa: E402
import eval_rgb_vs_rgbd_nme as ev         # noqa: E402
import stress_hole_eval as S              # noqa: E402

STEMS = ["color_2026_07_28_20_09_46_150157", "color_2026_07_28_20_09_50_087471"]


def rng_for(stem: str) -> np.random.Generator:
    """和 stress_hole_eval.py 完全相同的播种方式（跨进程可复现）。"""
    return np.random.default_rng(S.SEED + zlib.crc32(stem.encode("utf-8")) % 100000)


def main() -> None:
    weights = {
        "E120_s0": ("E120", sorted((S.TRAIN_ROOT / "e120_26_s0" / "weights").glob("best.pt"))[0]),
        "S8full_s0": ("S8", sorted((S.TRAIN_ROOT / "s8_dhca_26_s0" / "weights").glob("best.pt"))[0]),
    }
    models = {}
    for name, (kind, path) in weights.items():
        from ultralytics import YOLO
        models[name] = (kind, YOLO(str(path), task="pose"))

    for stem in STEMS:
        img5, _ = E8.read_5ch(stem, "test")
        h, w = img5.shape[:2]
        label = ev.load_pose_label(E8.LABELS / "test" / f"{stem}.txt", w, h)
        gt_box = label["box"]
        print(f"\n=== {stem} ===")
        for cond, real_d in (("A_0", img5[:, :, 3].copy()),
                             ("A_25", S.degrade_random(img5[:, :, 3], 0.25, rng_for(stem))),
                             ("A_50", S.degrade_random(img5[:, :, 3], 0.50, rng_for(stem))),
                             ("A_75", S.degrade_random(img5[:, :, 3], 0.75, rng_for(stem))),
                             ("A_100", np.zeros_like(img5[:, :, 3]))):
            row = f"  {cond:<6} 空洞 {S.hole_pct(real_d):>6.2f}%  "
            for name, (kind, model) in models.items():
                if kind == "E120":
                    img = img5[:, :, :4].copy()
                    img[:, :, 3] = real_d
                    result = ev.run_pose_model(model, img, S.CONF, S.IMGSZ)
                else:
                    img = img5.copy()
                    img[:, :, 3] = real_d
                    result = E8.infer_np(model, img, S.CONF, S.IMGSZ)
                boxes = result.boxes
                n = len(boxes)
                conf = float(boxes.conf.max()) if n else float("nan")
                best = ev.find_best_prediction(result, gt_box, S.MATCH_IOU)
                iou = float(best["iou"]) if best else float("nan")
                row += f"| {name}: 框 {n:>3} 最高conf {conf:.3f} IoU {iou:.3f} "
            print(row)


if __name__ == "__main__":
    main()
