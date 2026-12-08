"""只读：重跑 E120 三 seed 推理，导出 K3 带符号偏移与局部洞率的原始 CSV。

口径与 test_all.py 完全相同：conf=0.05 imgsz=640 rect=False augment=False IoU>=0.50，
预测-真值用同一套 eval helper。数字直接落盘，不手算。
"""
import csv, os, statistics, sys
from pathlib import Path
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
REPO = Path(__file__).resolve().parent
SIBLING = REPO.parent
SN = os.path.normcase(os.path.abspath(str(SIBLING)))
sys.path[:] = [e for e in sys.path if e and os.path.normcase(os.path.abspath(e)) != SN]

import cv2
import ultralytics
from ultralytics import YOLO

EV = SIBLING / "yolov8_rgbd_detection" / "YJJ_Pose_Scripts" / "04_eval"
sys.path.insert(0, str(EV))
import eval_rgb_vs_rgbd_nme as ev

DS = SIBLING / "Resource" / "hand_back" / "datasets" / "hand_r2"
TRAIN = SIBLING / "yolov8_rgbd_detection" / "runs" / "pose" / "runs" / "train_r2"
OUT = REPO / "runs" / "r2_eval" / "k3_diagnostic"
OUT.mkdir(parents=True, exist_ok=True)
CONF, IMGSZ, IOU = 0.05, 640, 0.5
K = 7

# 图与标签按 stem 对齐（与 test_all.py 一致）
img_map = {p.stem: p for p in (DS / "rgbd" / "images" / "test").glob("*.png")}
lab_map = {p.stem: p for p in (DS / "rgbd" / "labels" / "test").glob("*.txt")}
stems = sorted(set(img_map) & set(lab_map))

def local_hole(ch4, kp, win=15):
    h, w = ch4.shape
    x, y = int(round(kp[0])), int(round(kp[1]))
    x0, x1 = max(0, x - win // 2), min(w, x + win // 2 + 1)
    y0, y1 = max(0, y - win // 2), min(h, y + win // 2 + 1)
    patch = ch4[y0:y1, x0:x1]
    if patch.size == 0:
        return None
    return float((patch == 0).mean())

# 逐 seed 逐帧推理
per_rows = []
for seed in range(3):
    w = TRAIN / f"e120_26_s{seed}" / "weights" / "best.pt"
    model = YOLO(str(w))
    for stem in stems:
        img = cv2.imread(str(img_map[stem]), cv2.IMREAD_UNCHANGED)
        h, wd = img.shape[:2]
        gt = ev.load_pose_label(lab_map[stem], wd, h)
        result = ev.run_pose_model(model, img, CONF, IMGSZ)
        pred = ev.find_best_prediction(result, gt["box"], IOU)
        if not pred["matched"]:
            continue
        gk = gt["keypoints"]
        pk = pred["keypoints"]
        ch4 = img[:, :, 3]
        for k in range(K):
            if int(gk[k, 2]) <= 0:
                continue
            dx = float(pk[k, 0] - gk[k, 0])
            dy = float(pk[k, 1] - gk[k, 1])
            err = float(np.hypot(dx, dy))
            hole = local_hole(ch4, gk[k])
            per_rows.append({"seed": seed, "image": stem, "k": k,
                             "dx": dx, "dy": dy, "err_px": err,
                             "local_hole_pct": None if hole is None else hole * 100})

# 1) 逐帧逐点明细
with (OUT / "per_keypoint.csv").open("w", newline="", encoding="utf-8") as fh:
    wtr = csv.DictWriter(fh, fieldnames=["seed", "image", "k", "dx", "dy", "err_px", "local_hole_pct"])
    wtr.writeheader()
    for r in per_rows:
        wtr.writerow({**r, "dx": f"{r['dx']:.4f}", "dy": f"{r['dy']:.4f}",
                      "err_px": f"{r['err_px']:.4f}",
                      "local_hole_pct": "" if r["local_hole_pct"] is None else f"{r['local_hole_pct']:.4f}"})

# 2) 逐点汇总（K0~K6 的 dx/dy 均值std + 局部洞率），3 seed 汇总
summary = []
for k in range(K):
    rows = [r for r in per_rows if r["k"] == k]
    dxs = [r["dx"] for r in rows]
    dys = [r["dy"] for r in rows]
    errs = [r["err_px"] for r in rows]
    holes = [r["local_hole_pct"] for r in rows if r["local_hole_pct"] is not None]
    summary.append({"k": k, "n": len(rows),
                    "mean_dx": statistics.fmean(dxs), "mean_dy": statistics.fmean(dys),
                    "std_dx": statistics.stdev(dxs), "std_dy": statistics.stdev(dys),
                    "mean_err": statistics.fmean(errs),
                    "mean_hole_pct": statistics.fmean(holes) if holes else float("nan"),
                    "median_hole_pct": statistics.median(holes) if holes else float("nan")})
with (OUT / "keypoint_summary.csv").open("w", newline="", encoding="utf-8") as fh:
    wtr = csv.DictWriter(fh, fieldnames=["k", "n", "mean_dx", "mean_dy", "std_dx", "std_dy",
                                          "mean_err", "mean_hole_pct", "median_hole_pct"])
    wtr.writeheader()
    for r in summary:
        wtr.writerow({k: f"{v:.6f}" if isinstance(v, float) else v for k, v in r.items()})

print(f"匹配帧数: {sum(1 for s in range(3) for _ in stems)} × 3 seed = {len(stems)} 帧/seed")
print("\n逐点汇总（3-seed 汇总，err_px 与 K3 偏移）:")
print(f"{'点':>3}{'mean_dx':>11}{'mean_dy':>11}{'std_dx':>10}{'std_dy':>10}{'mean_err':>11}{'洞率%':>9}")
for r in sorted(summary, key=lambda x: -x["mean_err"]):
    print(f"K{r['k']:<2}{r['mean_dx']:>11.3f}{r['mean_dy']:>11.3f}{r['std_dx']:>10.3f}"
          f"{r['std_dy']:>10.3f}{r['mean_err']:>11.3f}{r['mean_hole_pct']:>9.3f}")
print(f"\n已落盘: {OUT/'per_keypoint.csv'} / {OUT/'keypoint_summary.csv'}")
