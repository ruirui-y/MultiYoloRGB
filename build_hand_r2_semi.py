r"""第 13 轮：把 s7/s9/s11 的 5-seed 教师集成伪标签并进训练集，生成两套数据集。

产出（两套一一对应，唯一差别是第 4 通道的来源）：
    Resource\hand_back\datasets\hand_r2_semi\rgbd        ← real_d（原生实采，洞 12.95%）
    Resource\hand_back\datasets\hand_r2_semi_fuse\rgbd   ← fused_d（洞外真实 + 洞里生成，洞 0%）

    两套的 val(30) / test(89) 与 hand_r2 逐字节相同；
    train = 146 张真值（s1+s3，逐字节相同）+ N 张伪标签帧（s7/s9/s11 的 RGB + 实采/融合第 4 通道）。
    伪标签帧数超过 200 时，按任务书要求把真值复制成 2×（用 __r1 后缀重命名），用于平衡比例。

用法：
    python build_hand_r2_semi.py                 # 全量重建（--force 允许覆盖已存在目录）
    python build_hand_r2_semi.py --skip-fuse     # 只建 hand_r2_semi
"""

import argparse
import filecmp
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

import build_hand_r2 as B
import paths

sys.stdout.reconfigure(encoding="utf-8")

DATA = paths.DATASET_PARENT                    # H:\YJJ\Yolo_RGBD\Resource\hand_back\datasets
SRC_REAL = DATA / "hand_r2" / "rgbd"          # 4 通道真值（原生实采第 4 层）
SRC_FUSE = DATA / "hand_r2_fuse" / "rgbd"     # 4 通道真值（融合第 4 层）
RAW = paths.SESSION_ROOT                      # H:\YJJ\Yolo_RGBD\Resource\hand_back\raw
PSEUDO_DIR = paths.REPO / "runs" / "r2_eval" / "semi_pseudo"
GEN_WEIGHTS = paths.REPO / "yolo26n-depth.pt"
SPLITS = ("train", "val", "test")


def parse_args():
    p = argparse.ArgumentParser(description="生成 hand_r2_semi / hand_r2_semi_fuse")
    p.add_argument("--pseudo-dir", default=str(PSEUDO_DIR))
    p.add_argument("--src-real", default=str(SRC_REAL))
    p.add_argument("--src-fuse", default=str(SRC_FUSE))
    p.add_argument("--force", action="store_true", help="已存在目录直接删掉重建")
    p.add_argument("--skip-fuse", action="store_true", help="只建 hand_r2_semi")
    return p.parse_args()


def copy_tree_split(src_root, dst_root, split):
    """按 split 复制 images+labels，保证逐字节一致。"""
    n = 0
    for kind in ("images", "labels"):
        dst = dst_root / kind / split
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted((src_root / kind / split).iterdir()):
            if f.is_file():
                shutil.copy2(f, dst / f.name)
                n += 1
    return n


def repeat_real_train(dst_root, times):
    """把真值 train 再复制 times-1 份，用 __r{k} 后缀重命名（保持图/标签同名前缀）。"""
    added = 0
    for k in range(1, times):
        for kind, ext in (("images", ".png"), ("labels", ".txt")):
            src_dir = dst_root / kind / "train"
            for f in sorted(src_dir.iterdir()):
                if f.is_file() and "__r" not in f.stem:
                    shutil.copy2(f, src_dir / f"{f.stem}__r{k}{ext}")
                    added += 1
    return added


def write_pseudo_pair(session, stem, img_path, out_real, out_fuse, gen_model, label_text):
    """为一帧伪标签图写两套 4 通道 png：real_d 版与 fused_d 版。"""
    bgr = cv2.imread(str(img_path), cv2.IMREAD_UNCHANGED)[:, :, :3]
    ts = stem[len("color_"):] if stem.startswith("color_") else stem
    npy_path = RAW / session / "npy" / ("depth_" + ts + ".npy")

    real_ch4 = B.encode_depth(npy_path, "raw", B.DEPTH_LOW, B.DEPTH_HIGH)
    if real_ch4.shape != bgr.shape[:2]:
        raise RuntimeError(f"尺寸不一致 {stem}: {real_ch4.shape} vs {bgr.shape[:2]}")
    gen_ch4 = B.predict_gen_ch4(gen_model, img_path, bgr.shape[:2], 1.0, 99.0)
    fuse_ch4, fuse_stat = B.fuse_ch4(npy_path, gen_ch4, B.DEPTH_LOW, B.DEPTH_HIGH)

    # 先写标签再写图：写图中途崩掉不会留下"有图无标签"的假样本
    (out_real["labels"] / (stem + ".txt")).write_text(label_text, encoding="utf-8", newline="\n")
    cv2.imwrite(str(out_real["images"] / (stem + ".png")), np.dstack([bgr, real_ch4]))
    if out_fuse is None:
        return int((real_ch4 == 0).sum()), -1, fuse_stat
    (out_fuse["labels"] / (stem + ".txt")).write_text(label_text, encoding="utf-8", newline="\n")
    cv2.imwrite(str(out_fuse["images"] / (stem + ".png")), np.dstack([bgr, fuse_ch4]))
    return int((real_ch4 == 0).sum()), int((fuse_ch4 == 0).sum()), fuse_stat


def write_yaml(root):
    (root / "data_rgbd.yaml").write_text(
        f"path: {root.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "nc: 1\n"
        "names: {0: hand}\n"
        "rgbd: true\n"
        "channels: 4\n"
        "kpt_shape: [7, 3]\n",
        encoding="utf-8", newline="\n")


def self_check(out_root, src_root, n_pseudo, real_repeat):
    """四道自检：split 计数、val/test 逐字节相同、真值 train 逐字节相同、图标签配对。"""
    problems = []
    for split in SPLITS:
        ni = len(list((out_root / "images" / split).glob("*.png")))
        nl = len(list((out_root / "labels" / split).glob("*.txt")))
        if ni != nl:
            problems.append(f"{split}: 图 {ni} != 标签 {nl}")

        # val/test 必须与源数据集逐字节相同
        if split in ("val", "test"):
            for f in sorted((src_root / "images" / split).glob("*.png")):
                if not filecmp.cmp(f, out_root / "images" / split / f.name, shallow=False):
                    problems.append(f"{split} 图像不一致: {f.name}")
                    break
            for f in sorted((src_root / "labels" / split).glob("*.txt")):
                if not filecmp.cmp(f, out_root / "labels" / split / f.name, shallow=False):
                    problems.append(f"{split} 标签不一致: {f.name}")
                    break

    # 真值 train 逐字节相同（伪标签帧的名字来自 s7/s9/s11，不与 s1/s3 冲突）
    same = diff = 0
    for f in sorted((src_root / "images" / "train").glob("*.png")):
        target = out_root / "images" / "train" / f.name
        if not target.is_file():
            problems.append(f"真值 train 缺图: {f.name}")
            break
        if filecmp.cmp(f, target, shallow=False):
            same += 1
        else:
            diff += 1
    if diff:
        problems.append(f"真值 train 有 {diff} 张与源不一致")

    # 第 4 通道确实是 4 通道
    sample = sorted((out_root / "images" / "train").glob("*.png"))[0]
    im = cv2.imread(str(sample), cv2.IMREAD_UNCHANGED)
    if im.shape[2] != 4:
        problems.append(f"第 4 通道缺失: {sample.name} shape={im.shape}")

    n_train = len(list((out_root / "images" / "train").glob("*.png")))
    print(f"  {out_root.parent.name}: train {n_train}（真值 146×{real_repeat} + 伪标签 {n_pseudo}）"
          f" / val {len(list((out_root / 'images' / 'val').glob('*.png')))}"
          f" / test {len(list((out_root / 'images' / 'test').glob('*.png')))}"
          f"；真值逐字节相同 {same} 张")
    return problems


def main():
    args = parse_args()
    pseudo_dir = Path(args.pseudo_dir)
    sel_lines = [x.strip() for x in (pseudo_dir / "selected.txt").read_text(encoding="utf-8").splitlines() if x.strip()]
    if not sel_lines:
        raise SystemExit("伪标签清单为空，先跑 make_semi_pseudo.py")
    n_pseudo = len(sel_lines)
    real_repeat = 2 if n_pseudo > 200 else 1
    print(f"伪标签 {n_pseudo} 帧 → 真值重复 {real_repeat}×（阈值 200 帧）")

    targets = [("hand_r2_semi", Path(args.src_real), False)]
    if not args.skip_fuse:
        targets.append(("hand_r2_semi_fuse", Path(args.src_fuse), True))
    for name, _, _ in targets:
        out = DATA / name
        if out.exists():
            if not args.force:
                raise SystemExit(f"{out} 已存在；要重建请加 --force")
            shutil.rmtree(out)
        (out / "rgbd" / "images").mkdir(parents=True, exist_ok=True)
        (out / "rgbd" / "labels").mkdir(parents=True, exist_ok=True)

    from ultralytics import YOLO
    print(f"载入生成深度模型 {GEN_WEIGHTS.name}（伪标签帧要现算第 4 通道）")
    gen_model = YOLO(str(GEN_WEIGHTS))

    # 第一步：真值 val/test 逐字节搬运 + train 搬运
    for name, src_root, _ in targets:
        out_root = DATA / name / "rgbd"
        for split in SPLITS:
            n = copy_tree_split(src_root, out_root, split)
            print(f"  {name} {split}: 复制 {n} 个文件")
        if real_repeat > 1:
            added = repeat_real_train(out_root, real_repeat)
            print(f"  {name} train: 追加真值副本 {added} 个文件")

    # 第二步：伪标签帧两套通道各写一份
    holes_real = holes_fuse = 0
    fuse_holes, fuse_sat, fuse_fit_fail = [], [], 0
    for i, line in enumerate(sel_lines, 1):
        session, stem = line.split("/")
        img_path = RAW / session / "image" / (stem + ".jpg")
        label_text = (pseudo_dir / "labels" / (stem + ".txt")).read_text(encoding="utf-8")
        out_real = {"images": DATA / "hand_r2_semi" / "rgbd" / "images" / "train",
                    "labels": DATA / "hand_r2_semi" / "rgbd" / "labels" / "train"}
        out_fuse = None
        if not args.skip_fuse:
            out_fuse = {"images": DATA / "hand_r2_semi_fuse" / "rgbd" / "images" / "train",
                        "labels": DATA / "hand_r2_semi_fuse" / "rgbd" / "labels" / "train"}
        hr, hf, fstat = write_pseudo_pair(session, stem, img_path, out_real, out_fuse, gen_model, label_text)
        holes_real += hr
        holes_fuse += hf
        if fstat:
            fuse_holes.append(fstat["hole_pct"])
            if not fstat.get("fit_ok", False):
                fuse_fit_fail += 1
            elif "hole_saturated_pct" in fstat:
                fuse_sat.append(fstat["hole_saturated_pct"])
        if i % 50 == 0:
            print(f"  伪标签 {i}/{n_pseudo}")

    # 第三步：写 yaml + 自检
    problems = []
    for name, src_root, _ in targets:
        out_root = DATA / name / "rgbd"
        write_yaml(out_root)
        problems += [f"{name}: {p}" for p in self_check(out_root, src_root, n_pseudo, real_repeat)]

    total_px = n_pseudo * 720 * 1280
    print(f"\n伪标签帧洞像素：实采第 4 通道 {holes_real}（{holes_real / total_px:.4%}）、"
          f"融合第 4 通道 {holes_fuse}（{holes_fuse / total_px:.4%}）")
    if fuse_holes:
        print(f"融合通道洞占比：均值 {np.mean(fuse_holes):.4f}%  中位 {np.median(fuse_holes):.4f}%"
              f"  最大 {max(fuse_holes):.4f}%；洞里填成饱和(255) 比例 均值 {np.mean(fuse_sat):.4f}%"
              f"；拟合失败 {fuse_fit_fail} 帧")
    if problems:
        print("自检失败：")
        for p in problems:
            print("  -", p)
        raise SystemExit(1)
    print("自检全部通过（split 计数 / val+test 逐字节 / 真值 train 逐字节 / 4 通道）")


if __name__ == "__main__":
    main()
