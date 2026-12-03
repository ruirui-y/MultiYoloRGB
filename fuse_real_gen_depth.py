r"""把「传感器真实深度」和「26 生成的深度」融合：有效处用真实值，空洞处用对齐后的生成值。

为什么这么做
------------
手背数据集用的深度已经被上游过了一层滤波（`raw/*/out_npy_filtered`），空洞填掉了，
但填得不好：**洞区里 28.6% 的像素 > 1850mm，编码后饱和成 254（最远）**，
而真实区只有 0.43% 超过 1850。也就是说模型一直在吃一批假的"很远"的点。

两边的毛病正好互补：

    真实深度（传感器）          生成深度（26 从 RGB 算）
    ✅ 有绝对尺度（毫米）        ✅ 没有空洞，处处有值
    ✅ 洞以外都准                ✅ 结构对、边缘平滑
    ❌ 11~13% 像素是洞           ❌ 没有绝对尺度，只有相对形状

所以：**洞以外用传感器原值，洞里用"对齐到毫米"的生成深度。**
这样既保住真实深度的绝对尺度，又不像上游滤波那样往洞里塞假远点。

做法
----
    ① 读 raw npy，`d==0 或 d==65535` 记为洞
    ② 洞以外：ch4 = 1 + (clip(d,low,high) - low) * 254/(high-low)      ← 与主仓编码完全一致
    ③ 在洞以外的像素上最小二乘拟合 a, b 使 (a·G + b) ≈ ch4_real，其中 G 是生成深度的第 4 层
    ④ 洞里：ch4 = clip(a·G + b, 1, 254)
    ⑤ 前三通道原样保留，写出 4 通道 png

产出（结构与其它派生数据集一致）
--------------------------------
    <dst>/{rgb,rgbd}/{images,labels}/<split>
    <dst>/data_rgbd_fuse.yaml

用法
----
    .venv\Scripts\python.exe fuse_real_gen_depth.py --force
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

import paths

DATASETS = paths.DATASET_PARENT
RAW_ROOT = paths.HAND_BACK_ROOT / "raw"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}

LOW, HIGH = 1100.0, 1850.0        # 手背实测的深度范围，与主仓编码一致
SATURATED = 255                    # 编码是 low->1 / high->255，255 就是「饱和成最远」

DEFAULT_TRAIN_SRC = DATASETS / "hand" / "rgbd"
DEFAULT_TRAIN_GEN = DATASETS / "hand_gen" / "rgbd"
DEFAULT_TRAIN_DST = DATASETS / "hand_fuse" / "rgbd"
DEFAULT_TEST_SRC = DATASETS / "hand_common" / "rgbd"
DEFAULT_TEST_GEN = DATASETS / "hand_common_gen" / "rgbd"
DEFAULT_TEST_DST = DATASETS / "hand_common_fuse" / "rgbd"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="真实深度 + 生成深度 融合（生成深度补洞）")
    p.add_argument("--train-src", default=str(DEFAULT_TRAIN_SRC), help="训练集 rgbd 目录（取 RGB、标签、帧列表）")
    p.add_argument("--train-gen", default=str(DEFAULT_TRAIN_GEN))
    p.add_argument("--train-dst", default=str(DEFAULT_TRAIN_DST))
    p.add_argument("--test-src", default=str(DEFAULT_TEST_SRC), help="测试集 rgbd 目录")
    p.add_argument("--test-gen", default=str(DEFAULT_TEST_GEN))
    p.add_argument("--test-dst", default=str(DEFAULT_TEST_DST))
    p.add_argument("--raw-root", default=str(RAW_ROOT))
    p.add_argument("--base", choices=["filtered", "raw"], default="filtered",
                   help="洞以外用哪份值：filtered=数据集现有（补过洞的滤波版），raw=原始 npy 直接编码")
    p.add_argument("--fill", choices=["gen", "none", "median", "inpaint", "blend"],
                   default="gen",
                   help="洞里怎么处理：gen=对齐后的生成深度；none=保持 0；"
                        "median=填该图有效区中位数；inpaint=OpenCV Telea 修补；"
                        "blend=全图按 --blend-weight 与生成深度加权混合")
    p.add_argument("--blend-weight", type=float, default=0.5,
                   help="--fill blend 时真实深度占的权重 w，融合值 = w·底 + (1−w)·对齐后的生成深度")
    p.add_argument("--class-name", default="hand")
    p.add_argument("--kpt", type=int, default=7)
    p.add_argument("--force", action="store_true")
    return p.parse_args()


def build_npy_index(raw_root: Path) -> dict:
    """stem（color_xxx）→ raw npy 路径。只收 <session>/npy/ 下的原始深度，不碰 filtered。"""
    index = {}
    for session in sorted(raw_root.iterdir()):
        if not session.is_dir():
            continue
        npy_dir = session / "npy"
        if not npy_dir.is_dir():
            continue
        for p in npy_dir.glob("depth_*.npy"):
            stem = "color_" + p.stem[len("depth_"):]
            index[stem] = p
    return index


def encode(depth: np.ndarray) -> np.ndarray:
    """与主仓一致的确定性编码：有效 -> 1..255，无效 -> 0。"""
    invalid = (depth == 0) | (depth == 65535)
    scale = 254.0 / (HIGH - LOW)
    c = np.clip(depth.astype(np.float64), LOW, HIGH)
    ch4 = np.zeros(depth.shape, dtype=np.float64)
    ch4[~invalid] = 1.0 + (c[~invalid] - LOW) * scale
    return np.clip(ch4, 0, 255).astype(np.uint8), invalid


def fuse_one(raw_npy: Path, gen_ch4: np.ndarray, base_ch4: np.ndarray,
             fill: str = "gen", weight: float = 0.5) -> tuple[np.ndarray, dict]:
    """返回融合后的第 4 层与该图统计。

    base_ch4 是「底」：洞以外用它的值。
    fill 决定洞里怎么办：gen=用对齐后的生成深度填，none=保持 0。
    """
    depth = np.load(raw_npy)
    _, invalid = encode(depth)
    hole = invalid
    stats = {"hole_pct": float(hole.mean() * 100)}

    valid = ~hole
    if fill == "none":
        # 不填洞：洞里保持 0（无效语义），底里原有的补值也一并清掉
        out = base_ch4.copy()
        out[hole] = 0
        stats["fit_ok"] = True
        stats["fill"] = "none"
        return out, stats

    if fill == "median":
        # 最笨的补法：整块洞填同一个数（该图有效区中位数）
        out = base_ch4.copy()
        if valid.any():
            out[hole] = int(np.median(base_ch4[valid]))
        stats["fit_ok"] = True
        stats["fill"] = "median"
        return out, stats

    if fill == "inpaint":
        # 经典图像补法：把洞当 mask，用周围像素推（Telea）
        out = base_ch4.copy()
        mask = hole.astype(np.uint8) * 255
        filled = cv2.inpaint(out, mask, 5, cv2.INPAINT_TELEA)
        out[hole] = filled[hole]
        out = np.clip(out, 1, 255).astype(np.uint8)
        stats["fit_ok"] = True
        stats["fill"] = "inpaint"
        return out, stats

    if fill == "blend":
        # 全图加权混合：每个像素都算 w·底 + (1-w)·对齐后的生成深度
        if valid.sum() < 50:
            return np.clip(gen_ch4.astype(np.float64), 1, 255).astype(np.uint8), {
                **stats, "fit_ok": False, "fill": "blend"}
        xs = gen_ch4[valid].astype(np.float64)
        ys = base_ch4[valid].astype(np.float64)
        a, b = np.polyfit(xs, ys, 1)
        aligned_full = a * gen_ch4.astype(np.float64) + b
        mixed = weight * base_ch4.astype(np.float64) + (1.0 - weight) * aligned_full
        out = np.clip(np.rint(mixed), 1, 255).astype(np.uint8)
        stats.update({"fit_ok": True, "a": float(a), "b": float(b),
                      "fill": "blend", "weight": float(weight)})
        return out, stats

    if valid.sum() < 50:
        # 整张都坏了，直接拿生成深度当结果
        return np.clip(gen_ch4.astype(np.float64), 1, 255).astype(np.uint8), {
            **stats, "fit_ok": False, "fill": "gen"}

    xs = gen_ch4[valid].astype(np.float64)
    ys = base_ch4[valid].astype(np.float64)
    if xs.std() < 1e-6:
        return base_ch4, {**stats, "fit_ok": False, "reason": "生成深度无起伏",
                          "fill": "gen"}

    a, b = np.polyfit(xs, ys, 1)
    stats.update({"fit_ok": True, "a": float(a), "b": float(b), "fill": "gen"})

    aligned = np.clip(np.rint(a * gen_ch4.astype(np.float64) + b), 1, 255)
    fused = np.where(hole, aligned, base_ch4.astype(np.float64))
    fused = np.clip(np.rint(fused), 1, 255).astype(np.uint8)

    if hole.any():
        stats["hole_saturated_pct"] = float((fused[hole] == SATURATED).mean() * 100)
        stats["hole_median"] = float(np.median(fused[hole]))
        stats["real_median"] = float(np.median(fused[valid]))
    # 洞以外必须与底完全一致（保证 A/B 只差洞里那部分）
    stats["outside_hole_identical"] = bool(
        np.array_equal(fused[valid], base_ch4[valid].astype(np.uint8)))
    return fused, stats


def build_split(src_rgbd: Path, gen_rgbd: Path, dst_rgbd: Path, npy_index: dict,
                force: bool, echo_label: str, base: str = "filtered",
                fill: str = "gen", weight: float = 0.5) -> dict:
    if dst_rgbd.exists():
        if not force:
            raise FileExistsError(f"{dst_rgbd} 已存在；要重建请加 --force")
        shutil.rmtree(dst_rgbd.parent)

    report = {}
    for split_dir in sorted((src_rgbd / "images").iterdir()):
        if not split_dir.is_dir():
            continue
        split = split_dir.name
        gen_split = gen_rgbd / "images" / split
        out_images = dst_rgbd / "images" / split
        out_labels = dst_rgbd / "labels" / split
        out_images.mkdir(parents=True, exist_ok=True)
        out_labels.mkdir(parents=True, exist_ok=True)

        rows = []
        for src_path in sorted(split_dir.iterdir()):
            if src_path.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            stem = src_path.stem
            raw_npy = npy_index.get(stem)
            if raw_npy is None:
                raise FileNotFoundError(f"raw npy 里找不到这一帧: {stem}")
            gen_path = gen_split / f"{stem}.png"
            if not gen_path.is_file():
                gen_path = next(gen_split.glob(f"{stem}.*"), None)
            if gen_path is None:
                raise FileNotFoundError(f"生成深度里找不到这一帧: {stem}")

            src_img = cv2.imread(str(src_path), cv2.IMREAD_UNCHANGED)
            if src_img is None or src_img.ndim != 3 or src_img.shape[2] != 4:
                raise ValueError(f"不是 4 通道图: {src_path}")
            gen_img = cv2.imread(str(gen_path), cv2.IMREAD_UNCHANGED)
            gen_ch4 = gen_img[:, :, 3]

            base_ch4 = (src_img[:, :, 3] if base == "filtered"
                        else encode(np.load(raw_npy))[0])
            fused_ch4, stats = fuse_one(raw_npy, gen_ch4, base_ch4, fill, weight)
            stats["image"] = stem
            rows.append(stats)
            cv2.imwrite(str(out_images / f"{stem}.png"),
                        np.dstack([src_img[:, :, :3], fused_ch4]))

            label_src = src_rgbd / "labels" / split / f"{stem}.txt"
            if label_src.is_file():
                shutil.copy2(label_src, out_labels / label_src.name)

        holes = [r for r in rows if r.get("hole_pct", 0) > 0.01]
        summary = {
            "images": len(rows),
            "frame_with_hole": len(holes),
            "hole_pct_median": round(float(np.median([r["hole_pct"] for r in rows])), 2),
            "fit_failed": sum(0 if r.get("fit_ok") else 1 for r in rows),
        }
        with_hole_stats = [r for r in rows if "hole_saturated_pct" in r]
        if with_hole_stats:
            summary["hole_saturated_pct_mean"] = round(
                float(np.mean([r["hole_saturated_pct"] for r in with_hole_stats])), 2)
            summary["hole_saturated_pct_max"] = round(
                float(np.max([r["hole_saturated_pct"] for r in with_hole_stats])), 2)
        a_list = [r["a"] for r in rows if r.get("fit_ok") and "a" in r]
        if a_list:
            summary["a_median"] = round(float(np.median(a_list)), 4)
            summary["b_median"] = round(float(np.median([r["b"] for r in rows
                                                         if "b" in r])), 3)
        report[split] = summary
        print(f"    {echo_label}/{split:<6} {summary['images']:>4} 张  "
              f"有洞 {summary['frame_with_hole']:>4} 张  "
              f"洞区饱和 {summary.get('hole_saturated_pct_mean', float('nan')):.1f}%  "
              f"拟合失败 {summary['fit_failed']}")

    # rgb 树原样复制（test_all 按 stem 对齐，两棵树都得在）
    rgb_src = src_rgbd.parent / "rgb"
    rgb_dst = dst_rgbd.parent / "rgb"
    if rgb_src.is_dir():
        shutil.copytree(rgb_src, rgb_dst, dirs_exist_ok=True)

    write_yaml(dst_rgbd, "hand", 7)
    return report


def write_yaml(dst: Path, class_name: str, kpt: int) -> Path:
    yaml_path = dst / "data_rgbd_fuse.yaml"
    yaml_path.write_text(
        "# 真实深度 + 生成深度 融合版（由 fuse_real_gen_depth.py 生成）\n"
        f"path: {dst.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        f"  0: {class_name}\n"
        "channels: 4\n"
        f"kpt_shape: [{kpt}, 3]\n",
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    args = parse_args()
    raw_root = Path(args.raw_root)
    print("=" * 92)
    print("真实深度 + 生成深度 融合：洞以外用传感器原值，洞里用对齐后的生成深度")
    print(f"编码范围 {LOW:.0f}~{HIGH:.0f} mm（与主仓一致）")
    print("=" * 92)

    index = build_npy_index(raw_root)
    print(f"raw npy 索引: {len(index)} 帧（只收 <session>/npy/，不碰 filtered）\n")

    report = {}
    for label, src, gen, dst in (
        ("train", Path(args.train_src), Path(args.train_gen), Path(args.train_dst)),
        ("test", Path(args.test_src), Path(args.test_gen), Path(args.test_dst)),
    ):
        for needed in (src, gen):
            if not needed.is_dir():
                raise FileNotFoundError(needed)
        print(f"{label}:  {src.parent.parent.name}")
        report[label] = build_split(src, gen, dst, index, args.force, label,
                                    args.base, args.fill, args.blend_weight)
        print(f"  配置 {dst / 'data_rgbd_fuse.yaml'}\n")

    out = Path(args.train_dst).parent / "fuse_report.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"统计已写入 {out}")


if __name__ == "__main__":
    main()
