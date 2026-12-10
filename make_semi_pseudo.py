r"""第 13 轮：右手无标注数据（s7/s9/s11）的 5-seed 教师集成伪标签生成。

数据源严格锁定三组右手无标注 session：
    Resource\hand_back\raw\session7_201408   (127 帧)
    Resource\hand_back\raw\session9_201943   ( 93 帧)
    Resource\hand_back\raw\session11_202425  ( 95 帧)
严禁触碰 session2/4/6/8/10/12（左手）、session5_200946（89 帧测试集）、session1/3（真值）。

三重门控（全部通过才入选）：
    ① 检出与框共识：5 个教师各自「唯一手部框」（conf>=0.50 的框恰好 1 个、最高 conf>=0.50），
       且每个教师的框与 5 框均值框 IoU >= 0.85
    ② 7 点坐标共识：sigma_nme = mean_k(||教师间坐标标准差||) / 框对角线 <= 0.015，
       再按 sigma_nme 升序取前 keep-frac（默认 0.6）
    ③ 合成：5 个教师的框与 7 点坐标逐坐标取中位数，vis 全部写 2

第 5 通道（生成深度）与第 4 通道（实采深度）严格复用 build_hand_r2.py 的函数：
    实采 ch4 = 1 + (clip(d,1100,1850)-1100)*254/750，截断取整，d==0/65535 -> 0
    生成 ch4 = yolo26n-depth.pt 输出按 1%/99% 分位归一化 -> 1~255（四舍五入）

用法：
    python make_semi_pseudo.py                # 全流程，落 stats / 标签 / 拼图
    python make_semi_pseudo.py --limit 20     # 只跑前 20 帧（冒烟）
"""

import argparse
import csv
import random
import sys
from pathlib import Path

import cv2
import numpy as np

import build_hand_r2 as B
import eval_s8
import paths

sys.stdout.reconfigure(encoding="utf-8")

RAW = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\raw")
OUT_DIR = paths.REPO / "runs" / "r2_eval" / "semi_pseudo"
STATS_CSV = paths.REPO / "runs" / "r2_eval" / "semi_pseudo_stats.csv"
MONTAGE = paths.REPO / "docs" / "figures-r2" / "semi_pseudo_check.png"

# 允许的右手无标注 session（铁律：其余一律不许读）
ALLOWED = ("session7_201408", "session9_201943", "session11_202425")
FORBIDDEN = ("session2_200247", "session4_200434", "session6_201035",
             "session8_201506", "session10_202022", "session12_202512",
             "session5_200946", "session1_200146", "session3_200348")

TEACHERS = [paths.REPO.parent / "yolov8_rgbd_detection" / "runs" / "pose" / "runs" / "train_r2"
            / f"s8_dhca_26_s{i}" / "weights" / "best.pt" for i in range(5)]
GEN_WEIGHTS = paths.REPO / "yolo26n-depth.pt"

CONF_DET = 0.25          # 教师推理阈值（与指令一致）
CONF_BOX = 0.50          # 进入门控①的最低置信度
IOU_MIN = 0.85           # 与均值框的最小 IoU
SIGMA_MAX = 0.015        # 归一化坐标离散度上限
KEYPOINTS = 7


def parse_args():
    p = argparse.ArgumentParser(description="右手无标注数据 5-seed 教师伪标签")
    p.add_argument("--keep-frac", type=float, default=0.6,
                   help="门控②按 sigma_nme 升序保留的比例（0.5~0.6，目标 100~200 帧）")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 帧（冒烟用）")
    p.add_argument("--out-dir", default=str(OUT_DIR))
    return p.parse_args()


def list_frames(session):
    """列出某 session 里 image + npy 齐全的帧（右手无标注数据没有 labels 目录）。"""
    if session not in ALLOWED:
        raise ValueError(f"session {session} 不在允许列表里（铁律）")
    base = RAW / session
    stems = []
    for img in sorted((base / "image").glob("*.jpg")):
        stem = img.stem
        ts = stem[len("color_"):] if stem.startswith("color_") else stem
        if (base / "npy" / ("depth_" + ts + ".npy")).is_file():
            stems.append(stem)
    return stems


def build_5ch(session, stem, gen_model):
    """按 build_hand_r2 的口径拼 5 通道：BGR + 实采 ch4 + 生成 ch4。"""
    base = RAW / session
    ts = stem[len("color_"):] if stem.startswith("color_") else stem
    img_path = base / "image" / (stem + ".jpg")
    npy_path = base / "npy" / ("depth_" + ts + ".npy")

    bgr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)
    if bgr is None:
        raise RuntimeError(f"读图失败: {img_path}")
    bgr = bgr[:, :, :3]
    real_ch4 = B.encode_depth(npy_path, "raw", B.DEPTH_LOW, B.DEPTH_HIGH)
    gen_ch4 = B.predict_gen_ch4(gen_model, img_path, bgr.shape[:2], 1.0, 99.0)
    if real_ch4.shape != bgr.shape[:2] or gen_ch4.shape != bgr.shape[:2]:
        raise RuntimeError(f"通道尺寸不一致: {real_ch4.shape} {gen_ch4.shape} {bgr.shape[:2]}")
    img5 = np.dstack([bgr[:, :, 0], bgr[:, :, 1], bgr[:, :, 2], real_ch4, gen_ch4])
    return img5.astype(np.uint8), real_ch4


def iou_xyxy(a, b):
    """两个 xyxy 框的 IoU。"""
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def analyse_frame(teachers, img5, conf_det, imgsz):
    """跑 5 个教师，返回 (每人 top 框/关键点/置信度/n_high, 诊断字典)。"""
    boxes, kpts, confs, n_high = [], [], [], []
    for model in teachers:
        res = eval_s8.infer_np(model, img5, conf_det, imgsz)
        if res.boxes is None or len(res.boxes) == 0:
            return None, {"n_high": 0, "reason": "no_detect"}
        bx = res.boxes.xyxy.detach().cpu().numpy()
        cf = res.boxes.conf.detach().cpu().numpy()
        kp = res.keypoints.xy.detach().cpu().numpy()
        if kp.shape[1] != KEYPOINTS:
            return None, {"n_high": int((cf >= CONF_BOX).sum()), "reason": f"kpt_{kp.shape[1]}"}
        order = np.argsort(-cf)
        n_high.append(int((cf >= CONF_BOX).sum()))
        boxes.append(bx[order[0]])
        confs.append(float(cf[order[0]]))
        kpts.append(kp[order[0]])

    if any(n != 1 for n in n_high):
        return None, {"n_high": max(n_high), "reason": "not_unique"}
    if min(confs) < CONF_BOX:
        return None, {"n_high": 1, "reason": "low_conf"}

    boxes = np.stack(boxes)                       # (5,4)
    kpts = np.stack(kpts)                         # (5,7,2)
    mean_box = boxes.mean(axis=0)
    ious = [iou_xyxy(b, mean_box) for b in boxes]
    diag = float(np.hypot(mean_box[2] - mean_box[0], mean_box[3] - mean_box[1]))
    if diag <= 1.0:
        return None, {"n_high": 1, "reason": "bad_box"}

    sigma = np.linalg.norm(kpts.std(axis=0), axis=1) / diag     # (7,) 每点归一化离散度
    info = {
        "n_high": 1,
        "reason": "",
        "conf_min": float(min(confs)),
        "iou_min": float(min(ious)),
        "sigma_mean": float(sigma.mean()),
        "sigma_max": float(sigma.max()),
        "diag": diag,
    }
    return {"boxes": boxes, "kpts": kpts, "mean_box": mean_box, "sigma": sigma}, info


def synth_label(mean_box, kpts, width, height):
    """中位数框 + 中位数关键点 → YOLO pose 标签行（全部 vis=2），坐标归一化。"""
    cx = (mean_box[0] + mean_box[2]) / 2.0
    cy = (mean_box[1] + mean_box[3]) / 2.0
    bw = mean_box[2] - mean_box[0]
    bh = mean_box[3] - mean_box[1]
    pieces = ["0", f"{cx / width:.6f}", f"{cy / height:.6f}",
              f"{bw / width:.6f}", f"{bh / height:.6f}"]
    for i in range(KEYPOINTS):
        pieces += [f"{kpts[i, 0] / width:.6f}", f"{kpts[i, 1] / height:.6f}", "2"]
    return " ".join(pieces) + "\n"


def draw_montage(items, out_path, cols=4):
    """随机抽若干入选帧画框与关键点，人工核对是不是右手、7 点顺序是否错位。"""
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    tiles = []
    for it in items:
        img = cv2.imread(str(it["img"]))
        h, w = img.shape[:2]
        b = it["mean_box"]
        cv2.rectangle(img, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (0, 255, 0), 3)
        for i, (x, y) in enumerate(it["kpts"]):
            cv2.circle(img, (int(x), int(y)), 7, (0, 0, 255), -1)
            cv2.putText(img, str(i), (int(x) + 8, int(y) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 0), 3)
        cv2.putText(img, f"{it['session'][-6:]} {it['stem'][-6:]} sig={it['sigma_mean']:.4f}",
                    (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
        tiles.append(cv2.resize(img, (w // 3, h // 3)))
    th, tw = tiles[0].shape[:2]
    canvas = np.zeros((th * rows, tw * cols, 3), dtype=np.uint8)
    for i, tile in enumerate(tiles):
        r, c = divmod(i, cols)
        canvas[r * th:(r + 1) * th, c * tw:(c + 1) * tw] = tile
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), canvas)
    print(f"拼图 {out_path}（{len(tiles)} 帧，{rows}×{cols}）")


def main():
    args = parse_args()
    for bad in FORBIDDEN:
        assert bad not in ALLOWED, bad
    for t in TEACHERS:
        if not t.is_file():
            raise FileNotFoundError(f"教师权重缺失: {t}")
    if not GEN_WEIGHTS.is_file():
        raise FileNotFoundError(f"生成深度权重缺失: {GEN_WEIGHTS}")

    from ultralytics import YOLO
    print("载入 5 个教师（S8-full best）")
    teachers = [YOLO(str(t), task="pose") for t in TEACHERS]
    print(f"载入生成深度模型 {GEN_WEIGHTS.name}")
    gen_model = YOLO(str(GEN_WEIGHTS))

    # 第一步：逐帧推理 + 门控①
    rows, passed = [], []
    for session in ALLOWED:
        stems = list_frames(session)
        if args.limit:
            stems = stems[:args.limit]
        print(f"\n{session}: {len(stems)} 帧")
        for i, stem in enumerate(stems, 1):
            img5, _ = build_5ch(session, stem, gen_model)
            h, w = img5.shape[:2]
            teacher_out, info = analyse_frame(teachers, img5, CONF_DET, 640)
            row = {"session": session, "stem": stem, "reason": info.get("reason", ""),
                   "n_high": info.get("n_high", 0),
                   "conf_min": info.get("conf_min", ""), "iou_min": info.get("iou_min", ""),
                   "sigma_mean": info.get("sigma_mean", ""), "sigma_max": info.get("sigma_max", ""),
                   "diag": round(info.get("diag", 0.0), 2), "gate1": "", "selected": 0}
            gate1 = teacher_out is not None and info["iou_min"] >= IOU_MIN
            row["gate1"] = int(gate1)
            rows.append(row)
            if gate1:
                passed.append({"session": session, "stem": stem, "img": RAW / session / "image" / (stem + ".jpg"),
                               "width": w, "height": h, "sigma_mean": info["sigma_mean"],
                               "sigma_max": info["sigma_max"], "mean_box": teacher_out["mean_box"],
                               "kpts": np.median(teacher_out["kpts"], axis=0)})
            if i % 25 == 0:
                print(f"  {i}/{len(stems)} 通过门控① {len(passed)} 帧")

    # 第二步：门控②（sigma_nme 分位 + 阈值 + Top keep-frac）
    sigmas = np.array([p["sigma_mean"] for p in passed]) if passed else np.array([])
    if sigmas.size:
        pct = {q: float(np.percentile(sigmas, q)) for q in (10, 25, 50, 60, 75, 90)}
        print(f"\n门控①通过 {len(passed)} 帧；sigma_nme 分位 "
              + "  ".join(f"P{q}={v:.5f}" for q, v in pct.items()))
        order = sorted(range(len(passed)), key=lambda i: passed[i]["sigma_mean"])
        keep_n = max(1, int(round(len(passed) * args.keep_frac)))
        selected = [passed[i] for i in order[:keep_n] if passed[i]["sigma_mean"] <= SIGMA_MAX]
        cut = selected[-1]["sigma_mean"] if selected else None
        print(f"门控② sigma<={SIGMA_MAX} 且取前 {args.keep_frac:.0%} → 入选 {len(selected)} 帧"
              + (f"（实际阈值 {cut:.5f}）" if cut is not None else ""))
    else:
        selected = []
        print("门控①一帧都没通过")

    sel_keys = {p["session"] + "/" + p["stem"] for p in selected}
    for row in rows:
        row["selected"] = int(row["session"] + "/" + row["stem"] in sel_keys)

    # 第三步：写标签 + 统计 + 拼图
    out_dir = Path(args.out_dir)
    (out_dir / "labels").mkdir(parents=True, exist_ok=True)
    for p in selected:
        text = synth_label(p["mean_box"], p["kpts"], p["width"], p["height"])
        (out_dir / "labels" / (p["stem"] + ".txt")).write_text(text, encoding="utf-8", newline="\n")
    (out_dir / "selected.txt").write_text(
        "".join(f"{p['session']}/{p['stem']}\n" for p in selected), encoding="utf-8", newline="\n")

    STATS_CSV.parent.mkdir(parents=True, exist_ok=True)
    cols = ["session", "stem", "n_high", "reason", "conf_min", "iou_min", "sigma_mean",
            "sigma_max", "diag", "gate1", "selected"]
    with STATS_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols)
        writer.writeheader()
        writer.writerows(rows)

    per_session = {}
    for session in ALLOWED:
        total = sum(1 for r in rows if r["session"] == session)
        g1 = sum(1 for r in rows if r["session"] == session and r["gate1"])
        sel = sum(1 for r in rows if r["session"] == session and r["selected"])
        per_session[session] = (total, g1, sel)
        print(f"  {session}: 总 {total} → 门控① {g1} → 入选 {sel}")
    print(f"合计：总 {len(rows)} 帧 → 门控① {sum(1 for r in rows if r['gate1'])} 帧 "
          f"→ 入选 {len(selected)} 帧")
    print(f"统计落盘 {STATS_CSV}")

    random.seed(0)
    draw_montage(random.sample(selected, min(8, len(selected))), MONTAGE)


if __name__ == "__main__":
    main()
