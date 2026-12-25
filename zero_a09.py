"""A09 推理期深度置零：对 simam_only 全部 seed(0~7) 的 last.pt 各测一次。

seed 0~2 复用 A08 权重，seed 3~7 用 A09 新权重；只把测试图像第 4 通道置 0，
不改 RGB、标签和评测口径。输出在 runs/a09_simam_8seed/zero_depth/。
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import a07_dd_ema  # noqa: F401
import a08_p5_attn  # noqa: F401
import test_all
from a08_p5_attn import check_model
from collect_a021 import DATA
from train_a08 import dataset_hash, md5
from train_a09 import A08_ROOT, GROUPS, ROOT, SEEDS_ALL, SEEDS_OLD, TEST_COUNTS


def source_folder(group: str, seed: int) -> Path:
    base = A08_ROOT if seed in SEEDS_OLD else ROOT
    return base / group / f"s{seed}"


def read_summary(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_weight(group: str, seed: int) -> Path:
    base = source_folder(group, seed)
    meta = json.loads((base / "input.json").read_text(encoding="utf-8"))
    _, _, part = group.rsplit("_", 2)
    if meta.get("group") != group or meta.get("seed") != seed:
        raise ValueError(f"权重元数据不符：{base}")
    if meta.get("dataset_sha256") != dataset_hash(part):
        raise ValueError(f"权重训练数据已变化：{base}")
    hashes = json.loads((base / "trained.json").read_text(encoding="utf-8"))
    path = base / "train" / "weights" / "last.pt"
    if not path.is_file() or md5(path) != hashes.get("last"):
        raise ValueError(f"last.pt 缺失或指纹不符：{path}")
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=SEEDS_ALL)
    args = parser.parse_args()
    group, seed = args.group, args.seed
    _, _, part = group.rsplit("_", 2)
    weight = verify_weight(group, seed)
    root, _, points = DATA[part]
    expected = TEST_COUNTS[part]
    dest = ROOT / "zero_depth" / group / f"s{seed}"
    if dest.exists():
        raise FileExistsError(f"拒绝覆盖零深度评测输出：{dest}")

    original_load = test_all.load_model
    original_read = test_all.read_image

    def load_external(path):
        model, _, head = original_load(path)
        check_model(model.model, group)
        if int(model.model.model[0].conv.weight.shape[1]) != 4:
            raise ValueError(f"评测模型不是 4 通道：{path}")
        return model, 4, head

    def read_zero(path, channels):
        image = original_read(path, channels)
        if channels == 4:
            image = image.copy()
            image[:, :, 3] = 0
        return image

    old_argv = sys.argv
    try:
        test_all.load_model = load_external
        test_all.read_image = read_zero
        sys.argv = [
            "test_all.py",
            "--split",
            "test",
            "--dataset-root",
            str(root),
            "--kpt",
            str(points),
            "--conf",
            "0.05",
            "--match-iou",
            "0.50",
            "--imgsz",
            "640",
            "--weights",
            str(weight),
            "--output-dir",
            str(dest),
        ]
        print("A09 零深度评测命令", " ".join(sys.argv), flush=True)
        test_all.main()
    finally:
        test_all.load_model = original_load
        test_all.read_image = original_read
        sys.argv = old_argv

    summary_path = dest / "summary.csv"
    config_path = dest / "run_config.json"
    per_image_path = dest / "per_image.csv"
    for path in (summary_path, config_path, per_image_path):
        if not path.is_file():
            raise RuntimeError(f"零深度评测未产出文件：{path}")
    rows = read_summary(summary_path)
    if [row["model"] for row in rows] != ["last"]:
        raise ValueError(f"零深度模型清单不符：{summary_path} {[r['model'] for r in rows]}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        cfg.get("split") != "test"
        or int(cfg.get("total_images", -1)) != expected
        or float(cfg.get("conf", -1)) != 0.05
        or float(cfg.get("match_iou", -1)) != 0.50
        or int(cfg.get("imgsz", -1)) != 640
    ):
        raise ValueError(f"零深度评测口径不符：{config_path} {cfg}")
    if int(rows[0]["total"]) != expected:
        raise ValueError(f"零深度评测帧数不符：{dest} {rows[0]}")
    print(
        "A09 零深度评测通过",
        group,
        seed,
        f"matched={rows[0]['matched']}/{rows[0]['total']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
