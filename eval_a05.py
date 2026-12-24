"""A05 独立测试集评测。正常评测 best+last；`--zero` 仅对 last 把第 4 路置零。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import a04_fusion  # noqa: F401  反序列化需要
import a03_fusion  # noqa: F401
import a05_common as common
import test_all
from train_a04 import check_model


def verify_trained(group_id: str, seed: int):
    folder = common.training_dir(group_id, seed)
    meta = json.loads((folder / "input.json").read_text(encoding="utf-8"))
    if meta["group_id"] != group_id or meta["seed"] != seed:
        raise ValueError(f"训练元数据不符：{folder}")
    _, _, part = common.parts(group_id)
    digest = common.dataset_hash(part)
    if meta["dataset_sha256"] != digest:
        raise ValueError(f"测试/训练数据已变化：{folder}")
    hashes = json.loads((folder / "trained.json").read_text(encoding="utf-8"))
    for kind in ("best", "last"):
        path = common.weights(group_id, seed, kind)
        if not path.is_file():
            raise FileNotFoundError(path)
        if common.md5(path) != hashes.get(kind):
            raise ValueError(f"权重指纹不符：{path}")
    return meta


def read_summary(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=common.GROUPS)
    parser.add_argument("seed", type=int, choices=common.SEEDS_NEW)
    parser.add_argument("--zero", action="store_true")
    args = parser.parse_args()
    group_id = args.group
    seed = args.seed
    mode, net, part = common.parts(group_id)
    verify_trained(group_id, seed)
    root, _, points, counts = common.DATA[part]
    dest = common.training_dir(group_id, seed) / ("zero_test" if args.zero else "test")
    if dest.exists():
        raise FileExistsError(f"拒绝覆盖评测输出：{dest}")
    kinds = ("last",) if args.zero else ("best", "last")
    weight_paths = [common.weights(group_id, seed, kind) for kind in kinds]
    original_load = test_all.load_model
    original_read = test_all.read_image

    def load_external(path):
        model, _, head = original_load(path)
        if mode == "native":
            common.check_native_model(model.model, group_id)
        else:
            check_model(model.model, group_id)
        # A04 的 3ch 主干也吃外部 4ch BGRD；统一让 test_all 读 rgbd 目录。
        return model, 4, head

    def read_zero(path, channels):
        image = original_read(path, channels)
        if channels == 4:
            image = image.copy()
            image[:, :, 3] = 0
        return image

    old_argv = sys.argv
    try:
        if args.zero:
            test_all.read_image = read_zero
        test_all.load_model = load_external
        sys.argv = [
            "test_all.py", "--split", "test", "--dataset-root", str(root),
            "--kpt", str(points), "--conf", "0.05", "--match-iou", "0.50",
            "--imgsz", "640", "--weights", *map(str, weight_paths),
            "--output-dir", str(dest),
        ]
        print("A05 评测命令", " ".join(sys.argv), flush=True)
        test_all.main()
    finally:
        test_all.load_model = original_load
        test_all.read_image = original_read
        sys.argv = old_argv

    summary_path = dest / "summary.csv"
    config_path = dest / "run_config.json"
    if not summary_path.is_file() or not config_path.is_file():
        raise RuntimeError(f"评测未产生产物：{dest}")
    rows = read_summary(summary_path)
    if [r["model"] for r in rows] != list(kinds):
        raise ValueError(f"评测模型清单不符：{dest} {[r['model'] for r in rows]}")
    expected = counts["test"]
    for row in rows:
        if int(row["total"]) != expected:
            raise ValueError(f"测试帧数不符：{dest} {row}")
        if int(row["matched"]) != expected:
            raise ValueError(f"未满命中：{dest} {row['model']} {row['matched']}/{row['total']}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg["total_images"] != expected or cfg["split"] != "test":
        raise ValueError(f"配置不符：{config_path}")
    print("A05 评测通过", common.label(group_id), seed, "zero" if args.zero else "normal", flush=True)


if __name__ == "__main__":
    main()
