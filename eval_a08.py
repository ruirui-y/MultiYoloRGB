"""A08 独立测试评测：对 best/last 各评一次，口径与 A02 完全一致。"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import statistics
from pathlib import Path

import a07_dd_ema  # noqa: F401  权重反序列化需要导入 EMA 所在模块
import a08_p5_attn  # noqa: F401  权重反序列化需要先导入自定义模型类
import test_all
from a08_p5_attn import GROUPS, check_model
from collect_a021 import DATA, REPO, SEEDS
from train_a08 import dataset_hash, md5

ROOT = REPO / "runs" / "a08_p5_attn"


def folder(group: str, seed: int) -> Path:
    return ROOT / group / f"s{seed}"


def weights(group: str, seed: int, kind: str) -> Path:
    return folder(group, seed) / "train" / "weights" / f"{kind}.pt"


def read_summary(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_trained(group: str, seed: int):
    base = folder(group, seed)
    meta = json.loads((base / "input.json").read_text(encoding="utf-8"))
    _, _, part = group.rsplit("_", 2)
    if meta.get("group") != group or meta.get("seed") != seed:
        raise ValueError(f"训练元数据不符：{base}")
    if meta.get("dataset_sha256") != dataset_hash(part):
        raise ValueError(f"训练数据已变化：{base}")
    hashes = json.loads((base / "trained.json").read_text(encoding="utf-8"))
    for kind in ("best", "last"):
        path = weights(group, seed, kind)
        if not path.is_file() or md5(path) != hashes.get(kind):
            raise ValueError(f"权重缺失或指纹不符：{path}")
    return meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    group, seed = args.group, args.seed
    _, _, part = group.rsplit("_", 2)
    verify_trained(group, seed)
    root, _, points = DATA[part]
    expected = {"hand": 89, "abd": 20}[part]
    dest = folder(group, seed) / "eval"
    if dest.exists():
        raise FileExistsError(f"拒绝覆盖评测输出：{dest}")

    kinds = ("best", "last")
    weight_paths = [weights(group, seed, kind) for kind in kinds]
    original_load = test_all.load_model

    def load_external(path):
        model, _, head = original_load(path)
        check_model(model.model, group)
        if int(model.model.model[0].conv.weight.shape[1]) != 4:
            raise ValueError(f"评测模型不是 4 通道：{path}")
        return model, 4, head

    old_argv = sys.argv
    try:
        test_all.load_model = load_external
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
            *map(str, weight_paths),
            "--output-dir",
            str(dest),
        ]
        print("A08 评测命令", " ".join(sys.argv), flush=True)
        test_all.main()
    finally:
        test_all.load_model = original_load
        sys.argv = old_argv

    summary_path = dest / "summary.csv"
    config_path = dest / "run_config.json"
    per_image_path = dest / "per_image.csv"
    for path in (summary_path, config_path, per_image_path):
        if not path.is_file():
            raise RuntimeError(f"评测未产出文件：{path}")
    rows = read_summary(summary_path)
    if [row["model"] for row in rows] != list(kinds):
        raise ValueError(f"评测模型清单不符：{summary_path} {[r['model'] for r in rows]}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if (
        cfg.get("split") != "test"
        or int(cfg.get("total_images", -1)) != expected
        or float(cfg.get("conf", -1)) != 0.05
        or float(cfg.get("match_iou", -1)) != 0.50
        or int(cfg.get("imgsz", -1)) != 640
    ):
        raise ValueError(f"评测口径不符：{config_path} {cfg}")
    for row in rows:
        if int(row["total"]) != expected:
            raise ValueError(f"评测帧数不符：{dest} {row}")

    per_image = read_summary(per_image_path)
    for kind in kinds:
        vals = [
            float(p[f"{kind}_nme"])
            for p in per_image
            if str(p[f"{kind}_matched"]).strip().lower() == "true"
        ]
        if vals:
            if abs(statistics.mean(vals) - float(rows[kinds.index(kind)]["nme"])) > 1e-8:
                raise ValueError(f"summary 与逐图均值不符：{dest} {kind}")
    print("A08 评测通过", group, seed, flush=True)


if __name__ == "__main__":
    main()
