r"""第 14 轮：实采深度空洞退化压力测试（零训练，只改推理输入）。

问题：实采深度越残缺，DH-CA 靠生成深度兜底的优势是不是越明显？

协议 A（全局随机丢点）：在当前有效像素里按固定种子随机再置零，额外丢弃 0/25/50/75/90/100%。
协议 B（框内连续块）：在手部框中心挖掉框面积 25% / 50% 的连续矩形，只挖实采深度。

铁律：RGB 三通道与生成深度（第 5 路）一个像素都不许动；退化只落在实采深度（第 4 路）。
同一档条件下所有模型看到的是同一张退化图（先算一次退化图，再喂给各模型），
这样 S8-full 与 E120 的逐图胜负才是配对的。

输入权重（全部第 6 轮已训好的 best.pt，零新增训练）：
    E120      5 seed  yolov8_rgbd_detection/runs/pose/runs/train_r2/e120_26_s{0..4}/weights/best.pt
    S8-full   5 seed  yolov8_rgbd_detection/runs/pose/runs/train_r2/s8_dhca_26_s{0..4}/weights/best.pt
    S8-nogen  3 seed  yolov8_rgbd_detection/runs/pose/runs/train_r2/s8_nogen_26_s{0,1,2}/weights/best.pt

输出：
    runs/r2_eval/r14_stress_per_image.csv       逐图 × 逐条件 × 逐权重
    runs/r2_eval/r14_hole_stress_summary.csv    条件 × 组 × seed（含实测空洞率、NME、命中、K3）
    runs/r2_eval/r14_hole_stress_keypoints.csv  条件 × 组 × K0~K6（池化）
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import zlib
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import eval_s8 as E8  # noqa: E402  （read_5ch / infer_np / REAL_IMAGES / LABELS / KEYPOINT_COUNT）
import eval_rgb_vs_rgbd_nme as ev  # noqa: E402
from ultralytics import YOLO  # noqa: E402

R2_EVAL = REPO / "runs" / "r2_eval"
TRAIN_ROOT = REPO.parent / "yolov8_rgbd_detection" / "runs" / "pose" / "runs" / "train_r2"
CONF = 0.05
IMGSZ = 640
MATCH_IOU = 0.50
SEED = 42
KEYPOINT_COUNT = 7

# 条件名 → （协议, 参数）
CONDITIONS: list[tuple[str, str, float]] = [
    ("A_0", "random", 0.00),
    ("A_25", "random", 0.25),
    ("A_50", "random", 0.50),
    ("A_75", "random", 0.75),
    ("A_90", "random", 0.90),
    ("A_100", "random", 1.00),
    ("B_25", "block", 0.25),
    ("B_50", "block", 0.50),
]

GROUPS = {
    "E120": ("e120_26_s", 5),
    "S8-full": ("s8_dhca_26_s", 5),
    "S8-nogen": ("s8_nogen_26_s", 3),
}


def degrade_random(real_d: np.ndarray, frac: float, rng: np.random.Generator) -> np.ndarray:
    """在当前有效像素里随机挑 frac 比例置零（frac=1.0 时整路清零）。"""
    out = real_d.copy()
    pos = np.flatnonzero(out.reshape(-1) > 0)
    if frac <= 0 or pos.size == 0:
        return out
    k = int(round(pos.size * frac))
    if k <= 0:
        return out
    if k >= pos.size:
        pick = pos
    else:
        pick = rng.choice(pos, size=k, replace=False)
    flat = out.reshape(-1)
    flat[pick] = 0
    return flat.reshape(out.shape)


def degrade_block(real_d: np.ndarray, area_frac: float, box: tuple[float, float, float, float]) -> np.ndarray:
    """在手部框中心挖一块面积占框 area_frac 的连续矩形（只挖实采深度）。"""
    out = real_d.copy()
    x1, y1, x2, y2 = box
    bw, bh = float(x2 - x1), float(y2 - y1)
    if bw <= 1 or bh <= 1 or area_frac <= 0:
        return out
    side = float(np.sqrt(area_frac))                 # 面积比开方 = 边长比
    cw, ch = bw * side, bh * side
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    ix1 = max(int(round(cx - cw / 2)), 0)
    ix2 = min(int(round(cx + cw / 2)), out.shape[1])
    iy1 = max(int(round(cy - ch / 2)), 0)
    iy2 = min(int(round(cy + ch / 2)), out.shape[0])
    out[iy1:iy2, ix1:ix2] = 0
    return out


def hole_pct(channel: np.ndarray) -> float:
    return float((channel == 0).mean() * 100.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="第 14 轮实采深度空洞退化压力测试（零训练）")
    p.add_argument("--split", default="test")
    p.add_argument("--limit", type=int, default=0, help="只跑前 N 张（0=全部，冒烟用）")
    p.add_argument("--conditions", default="", help="逗号分隔，只跑指定条件（冒烟用）")
    p.add_argument("--groups", default="", help="逗号分隔，只跑指定组（冒烟用）")
    p.add_argument("--out-prefix", default="r14", help="输出文件名前缀")
    return p.parse_args()


def load_group(name: str) -> list[dict]:
    prefix, n_seed = GROUPS[name]
    items = []
    for seed in range(n_seed):
        # S8-nogen 的目录名里没有 seed（第 5 轮只训了 3 颗），逐项兼容
        candidates = [TRAIN_ROOT / f"{prefix}{seed}" / "weights" / "best.pt",
                      TRAIN_ROOT / f"s8_nogen_26_s{seed}" / "weights" / "best.pt"]
        path = next((c for c in candidates if c.is_file()), None)
        if path is None:
            print(f"  [跳过] {name} seed {seed}：找不到 best.pt")
            continue
        model = YOLO(str(path), task="pose")
        items.append({"group": name, "seed": seed, "path": path,
                      "name": f"{name}_s{seed}", "model": model})
    return items


def main() -> None:
    args = parse_args()
    want_cond = [c.strip() for c in args.conditions.split(",") if c.strip()]
    want_group = [g.strip() for g in args.groups.split(",") if g.strip()]
    conditions = [c for c in CONDITIONS if not want_cond or c[0] in want_cond]

    stems = sorted(
        p.stem for p in (E8.REAL_IMAGES / args.split).iterdir()
        if p.is_file() and p.suffix.lower() in E8.IMAGE_EXTS
        and (E8.LABELS / args.split / f"{p.stem}.txt").is_file()
        and (E8.FUSE_IMAGES / args.split / f"{p.stem}.png").is_file()
    )
    if args.limit:
        stems = stems[:args.limit]
    print(f"第 14 轮空洞退化压力测试：{len(stems)} 张 {args.split} 图，{len(conditions)} 档条件")

    models: list[dict] = []
    for group in GROUPS:
        if want_group and group not in want_group:
            continue
        loaded = load_group(group)
        print(f"  {group}: 载入 {len(loaded)} 个权重")
        models.extend(loaded)

    # 先把 89 张原图与标签读进内存，退化图按条件现算
    cache: list[dict] = []
    for stem in stems:
        img5, real_d = E8.read_5ch(stem, args.split)
        h, w = img5.shape[:2]
        gt = ev.load_pose_label(E8.LABELS / args.split / f"{stem}.txt", w, h)
        cache.append({"stem": stem, "img5": img5, "real_d": real_d, "gt": gt})
    print(f"已缓存 {len(cache)} 张原图（RGB 与生成深度不动，只退化第 4 路）\n")

    rows: list[dict] = []
    for cond_name, mode, param in conditions:
        # 同一档条件下、同一张图只算一次退化图，所有模型共用（保证配对）
        degraded: list[np.ndarray] = []
        for item in cache:
            if mode == "random":
                # 用 crc32 而不是内置 hash()：内置 hash 每个进程都加盐，跨进程不可复现
                rng = np.random.default_rng(SEED + zlib.crc32(item["stem"].encode("utf-8")) % 100000)
                d = degrade_random(item["real_d"], param, rng)
            else:
                d = degrade_block(item["real_d"], param, item["gt"]["box"])
            degraded.append(d)
        real_hole = float(np.mean([hole_pct(d) for d in degraded]))
        print(f"=== {cond_name}（{mode} {param:.0%}）实测实采空洞率 {real_hole:.2f}% ===")

        started = time.perf_counter()
        for index, (item, d) in enumerate(zip(cache, degraded), start=1):
            img5 = item["img5"].copy()
            img5[:, :, 3] = d                       # 只改第 4 路
            img4 = img5[:, :, :4].copy()            # E120 是 4 通道
            row: dict = {"condition": cond_name, "image": item["stem"],
                         "hole_pct": round(hole_pct(d), 4)}
            for m in models:
                img = img4 if m["group"] == "E120" else img5
                # E120 是 4 通道模型，走通用推理入口；S8 系权重必须走 5 通道入口
                result = (ev.run_pose_model(m["model"], img, CONF, IMGSZ) if m["group"] == "E120"
                          else E8.infer_np(m["model"], img, CONF, IMGSZ))
                pred = ev.find_best_prediction(result, item["gt"]["box"], MATCH_IOU)
                key = m["name"]
                row[f"{key}_matched"] = bool(pred["matched"])
                if not pred["matched"]:
                    row[f"{key}_nme"] = None
                    for k in range(KEYPOINT_COUNT):
                        row[f"{key}_k{k}_px"] = None
                    continue
                nme_result = ev.calculate_nme(item["gt"]["box"], item["gt"]["keypoints"],
                                              pred["keypoints"])
                row[f"{key}_nme"] = float(nme_result["nme"])
                px = ev.extract_keypoint_pixel_errors(nme_result, KEYPOINT_COUNT)
                for k, value in enumerate(px):
                    row[f"{key}_k{k}_px"] = None if value is None else round(float(value), 4)
            rows.append(row)
            if index % 20 == 0 or index == len(cache):
                el = time.perf_counter() - started
                print(f"  进度 {index}/{len(cache)}  用时 {el:.0f}s", flush=True)

    R2_EVAL.mkdir(parents=True, exist_ok=True)
    per_image = R2_EVAL / f"{args.out_prefix}_stress_per_image.csv"
    fields = ["condition", "image", "hole_pct"]
    for m in models:
        n = m["name"]
        fields += [f"{n}_matched", f"{n}_nme"] + [f"{n}_k{k}_px" for k in range(KEYPOINT_COUNT)]
    with per_image.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n写入 {per_image}（{len(rows)} 行）")

    (R2_EVAL / f"{args.out_prefix}_stress_config.json").write_text(
        json.dumps({
            "eval": "stress_hole_eval.py", "round": 14, "split": args.split,
            "conf": CONF, "imgsz": IMGSZ, "match_iou": MATCH_IOU, "seed": SEED,
            "conditions": [{"name": c[0], "mode": c[1], "param": c[2]} for c in conditions],
            "images": len(cache),
            "weights": [{"group": m["group"], "seed": m["seed"], "path": str(m["path"])} for m in models],
        }, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
