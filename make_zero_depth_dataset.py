r"""生成"深度全零"版本的 RGBD 数据集（对照实验用，不修改原始数据）。

规则：第 4 通道（深度）所有像素一律置 0；其余三个通道、标签、目录结构原样复制。

用途：把"4 通道相对 3 通道的提升"拆开——
      结构还是 4 通道，但模型拿不到任何深度信息。
      如果这样的模型也能拿到同样的提升，说明提升来自"多一个通道"这个结构，
      而不是深度本身。见 docs/归档-第一轮/05-手心实验-全部实验记录.md 第 8 节。

产出（默认指向手心）：
    <dst>/{images,labels}/{train,val,test}
    <dst>/data_rgbd_zero.yaml

用法：
    .venv\\Scripts\\python.exe make_zero_depth_dataset.py --src <palm_dataset>/rgbd --dst <palm_dataset_zero>/rgbd
    .venv\\Scripts\\python.exe make_zero_depth_dataset.py --src ... --dst ... --force
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import cv2
import numpy as np

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成第 4 层全零的数据集")
    parser.add_argument("--src", required=True, help="源 rgbd 目录（含 images/ 与 labels/）")
    parser.add_argument("--dst", required=True, help="目标 rgbd 目录")
    parser.add_argument("--class-name", default="palm", help="写进 yaml 的类别名")
    parser.add_argument("--kpt", type=int, default=6, help="关键点数量")
    parser.add_argument("--force", action="store_true", help="目标已存在时先删掉")
    return parser.parse_args()


def zero_channel(image: np.ndarray) -> np.ndarray:
    """第 4 通道全部置 0，前三通道不动。"""
    out = image.copy()
    out[:, :, 3] = 0
    return out


def mirror_tree(src: Path, dst: Path, force: bool) -> dict[str, int]:
    """按相对路径整树复制；images/ 下的 4 通道图把第 4 层清零，其余原样复制。"""
    if dst.exists():
        if not force:
            raise FileExistsError(f"{dst} 已存在；确认要重建请加 --force")
        shutil.rmtree(dst)
    counts = {"images": 0, "labels": 0, "other": 0}
    for path in sorted(src.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(src)
        target = dst / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        in_images = relative.parts[0] == "images"
        if in_images and path.suffix.lower() in IMAGE_SUFFIXES:
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None or image.ndim != 3 or image.shape[2] != 4:
                raise ValueError(
                    f"不是 4 通道图: {path} shape={None if image is None else image.shape}")
            cv2.imwrite(str(target), zero_channel(image))
            counts["images"] += 1
        else:
            shutil.copy2(path, target)
            if path.suffix.lower() == ".txt":
                counts["labels"] += 1
            else:
                counts["other"] += 1
    return counts


def write_yaml(dst: Path, class_name: str, kpt: int) -> Path:
    yaml_path = dst / "data_rgbd_zero.yaml"
    yaml_path.write_text(
        "# 第 4 层全零版 RGBD 数据集配置（由 make_zero_depth_dataset.py 生成）\n"
        f"path: {dst.as_posix()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        f"  0: {class_name}\n"
        "channels: 4\n"
        "rgbd: true\n"
        f"kpt_shape: [{kpt}, 3]\n",
        encoding="utf-8",
    )
    return yaml_path


def main() -> None:
    args = parse_args()
    src = Path(args.src)
    dst = Path(args.dst)
    if not (src / "images").is_dir():
        raise FileNotFoundError(f"源目录缺 images/: {src}")

    print("=" * 96)
    print("生成第 4 层全零版数据集（结构仍为 4 通道，但没有任何深度信息）")
    print("=" * 96)
    counts = mirror_tree(src, dst, args.force)
    yaml_path = write_yaml(dst, args.class_name, args.kpt)
    print(f"{src} -> {dst}")
    print(f"  图片 {counts['images']} 张，标签 {counts['labels']} 个，其它 {counts['other']} 个")
    print(f"  训练配置：{yaml_path}")

    # 抽查：确认第 4 层真的全 0，且前三通道没被改动
    sample = next((dst / "images" / "train").iterdir())
    original = cv2.imread(str(src / "images" / "train" / sample.name), cv2.IMREAD_UNCHANGED)
    zeroed = cv2.imread(str(sample), cv2.IMREAD_UNCHANGED)
    print("\n抽查其中一张：")
    print(f"  尺寸/通道数: {zeroed.shape}")
    print(f"  前三通道未变: {bool(np.array_equal(original[:, :, :3], zeroed[:, :, :3]))}")
    print(f"  第 4 通道唯一值: {np.unique(zeroed[:, :, 3])}")


if __name__ == "__main__":
    main()
