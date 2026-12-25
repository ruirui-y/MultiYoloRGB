"""A11 独立测试评测：正常评 best+last；可选 --zero 只评 last 的深度置零。"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

import a06_rggate  # noqa: F401  反序列化需要
import a11_rg_ablate  # noqa: F401  反序列化需要
import test_all
from a03_fusion import SOURCES
from a04_fusion import check_model as a04_check
from collect_a021 import DATA
from train_a03 import md5
from train_a06 import dataset_hash
from train_a11 import GROUPS, ROOT, SEEDS_BY_GROUP, parse_group


TEST_COUNTS = {"hand": 89, "abd": 20}


def folder(group: str, seed: int) -> Path:
    return ROOT / group / f"s{seed}"


def weights(group: str, seed: int, kind: str) -> Path:
    return folder(group, seed) / "train" / "weights" / f"{kind}.pt"


def read_summary(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_trained(group: str, seed: int):
    if group not in GROUPS or seed not in SEEDS_BY_GROUP[group]:
        raise ValueError(f"未知 A11 组/种子：{group} {seed}")
    base = folder(group, seed)
    meta = json.loads((base / "input.json").read_text(encoding="utf-8"))
    _, _, part, _ = parse_group(group)
    if meta.get("group") != group or int(meta.get("seed", -1)) != seed:
        raise ValueError(f"训练元数据不符：{base}")
    if meta.get("dataset_sha256") != dataset_hash(part):
        raise ValueError(f"训练数据已变化：{base}")
    hashes = json.loads((base / "trained.json").read_text(encoding="utf-8"))
    for kind in ("best", "last"):
        path = weights(group, seed, kind)
        if not path.is_file() or md5(path) != hashes.get(kind):
            raise ValueError(f"权重缺失或指纹不符：{path}")
    return meta


def check_model(group: str, yolo_obj):
    actual = yolo_obj.model
    mode, net, part, kind = parse_group(group)
    if mode == "ablation":
        a11_rg_ablate.check_model(actual, group)
    elif group == "all_v11_hand":
        head = actual.model[-1]
        fusion = getattr(head, "fusion", None)
        if (fusion is None or fusion.variant != "all"
                or tuple(head.f) != SOURCES[net]
                or list(head.kpt_shape) != [7, 3]):
            raise ValueError(f"不是 A03 all_v11_hand 结构：{group}")
    else:
        a04_check(actual, group)


def run_test_all(group: str, root, points: int, expected: int, weight_paths, kinds, dest: Path, zero: bool):
    if dest.exists():
        raise FileExistsError(f"拒绝覆盖评测输出：{dest}")
    original_load = test_all.load_model
    original_read = test_all.read_image

    def load_external(path):
        model, channels, head = original_load(path)
        check_model(group, model)
        # 所有 A11 模型的对外接口都是四通道 BGRD。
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
        if zero:
            test_all.read_image = read_zero
        sys.argv = [
            "test_all.py", "--split", "test", "--dataset-root", str(root),
            "--kpt", str(points), "--conf", "0.05", "--match-iou", "0.50",
            "--imgsz", "640", "--weights", *map(str, weight_paths),
            "--output-dir", str(dest),
        ]
        print("A11 评测命令", " ".join(sys.argv), flush=True)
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
            raise RuntimeError(f"评测未产出文件：{path}")
    rows = read_summary(summary_path)
    if [row["model"] for row in rows] != list(kinds):
        raise ValueError(f"评测模型清单不符：{summary_path} {[r['model'] for r in rows]}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if (cfg.get("split") != "test" or int(cfg.get("total_images", -1)) != expected
            or float(cfg.get("conf", -1)) != 0.05 or float(cfg.get("match_iou", -1)) != 0.50
            or int(cfg.get("imgsz", -1)) != 640):
        raise ValueError(f"评测口径不符：{config_path} {cfg}")
    for row in rows:
        if int(row["total"]) != expected:
            raise ValueError(f"评测帧数不符：{dest} {row}")
    per_image = read_summary(per_image_path)
    if len(per_image) != expected:
        raise ValueError(f"per_image 行数不符：{dest} {len(per_image)} != {expected}")
    for kind in kinds:
        vals = [
            float(p[f"{kind}_nme"])
            for p in per_image
            if str(p.get(f"{kind}_matched", "")).strip().lower() == "true"
        ]
        if vals and abs(statistics.mean(vals) - float(rows[list(kinds).index(kind)]["nme"])) > 1e-8:
            raise ValueError(f"summary 与逐图均值不符：{dest} {kind}")
    return rows


def evaluate(group: str, seed: int, zero: bool = False):
    verify_trained(group, seed)
    _, _, part, _ = parse_group(group)
    root, _, points = DATA[part]
    expected = TEST_COUNTS[part]
    kinds = ("last",) if zero else ("best", "last")
    weight_paths = [weights(group, seed, kind) for kind in kinds]
    dest = folder(group, seed) / ("zero_eval" if zero else "eval")
    rows = run_test_all(group, root, points, expected, weight_paths, kinds, dest, zero)
    print("A11 评测通过", group, seed, "zero" if zero else "normal", flush=True)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int)
    parser.add_argument("--zero", action="store_true")
    args = parser.parse_args()
    evaluate(args.group, args.seed, zero=args.zero)
