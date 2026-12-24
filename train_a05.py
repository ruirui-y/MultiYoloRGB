"""A05 单次训练。A04 已确认的三种入口直接复用，另补 A02 原生 4 通道入口。

外部只通过 `run_a05_queue.py` 调度本文件；本文件不自行选择候选或改超参。
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

import a05_common as common
from train_a03 import OPTIONS, read_csv
from train_a04 import build, check_model, trainer_for


OPTIONS = dict(OPTIONS)
CODE_FILES = (
    "a05_common.py", "train_a05.py", "eval_a05.py", "collect_a05.py",
    "run_a05_queue.py", "test_a05_units.py", "a04_fusion.py", "a03_fusion.py",
    "train_a04.py", "train_a03.py", "collect_a021.py", "test_all.py", "paths.py",
)


def fingerprint():
    return {name: common.md5(common.REPO / name) for name in CODE_FILES if (common.REPO / name).is_file()}


def save_json(path: Path, value):
    with path.open("x", encoding="utf-8") as fh:
        json.dump(value, fh, ensure_ascii=False, indent=2, allow_nan=False)


def verify_weight(path: Path, group_id: str, kind: str):
    model = YOLO(str(path), task="pose").model
    mode, net, part = common.parts(group_id)
    if mode == "native":
        common.check_native_model(model, group_id)
    else:
        check_model(model, group_id)
    if kind not in common.KINDS:
        raise ValueError(kind)


def train(group_id: str, seed: int):
    if group_id not in common.GROUPS:
        raise ValueError(f"未知组：{group_id}")
    if seed not in common.SEEDS_NEW:
        raise ValueError("A05 新训练只允许 seeds 3..7")
    mode, net, part = common.parts(group_id)
    folder = common.training_dir(group_id, seed)
    if folder.exists():
        raise FileExistsError(f"输出目录已存在，拒绝覆盖：{folder}")
    root, _, points, counts = common.DATA[part]
    # 不依赖 PyYAML 以外的新工具；这里直接读 yaml 并核对。
    import yaml
    cfg = yaml.safe_load(common.data_yaml(part).read_text(encoding="utf-8-sig"))
    if (Path(cfg["path"]).resolve() != (root / "rgbd").resolve()
            or int(cfg.get("channels", 0)) != 4
            or list(cfg.get("kpt_shape", [])) != [points, 3]
            or cfg.get("train") != "images/train" or cfg.get("val") != "images/val"
            or int(cfg.get("nc", 0)) != 1):
        raise ValueError(f"数据 yaml 不符合 A05 口径：{common.data_yaml(part)}")
    common.check_a04_admission(part)
    digest = common.dataset_hash(part)
    start = common.weight_start(group_id)
    if not start.is_file():
        raise FileNotFoundError(start)
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(
        group_id=group_id, group_label=common.label(group_id), seed=seed,
        mode=mode, backbone=net, part=part,
        data=str(common.data_yaml(part)), yaml_md5=common.md5(common.data_yaml(part)),
        dataset_sha256=digest, weights=str(start), start_md5=common.md5(start),
        options=OPTIONS, code=fingerprint(), python=platform.python_version(),
        torch=str(torch.__version__), ultralytics=ultralytics.__version__,
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )
    save_json(folder / "input.json", meta)
    print(meta, flush=True)

    model = YOLO(str(start), task="pose")
    if mode == "native":
        model.train(data=str(common.data_yaml(part)), task="pose", seed=seed,
                    project=str(folder), name="train", exist_ok=False, **OPTIONS)
    else:
        # 直接复用 A04 的构建器、预训练迁移和训练器；不改 A04 源码。
        model.train(trainer=trainer_for(net, mode), data=str(common.data_yaml(part)),
                    task="pose", seed=seed, project=str(folder), name="train",
                    exist_ok=False, **OPTIONS)
    actual = Path(model.trainer.save_dir).resolve()
    expected = (folder / "train").resolve()
    print("实际训练目录", actual, flush=True)
    if actual != expected:
        raise RuntimeError(f"训练目录发生变化：{actual} != {expected}")
    rows = read_csv(actual / "results.csv")
    if [int(r["epoch"]) for r in rows] != list(range(1, 121)):
        raise RuntimeError(f"轮次不连续：{len(rows)}")
    hashes = {}
    for kind in common.KINDS:
        path = actual / "weights" / f"{kind}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        verify_weight(path, group_id, kind)
        hashes[kind] = common.md5(path)
    save_json(folder / "trained.json", hashes)
    print("A05 训练完成", common.label(group_id), seed, hashes, flush=True)


def finalize_existing(group_id: str, seed: int):
    """只对已实际跑完 120 轮的目录补验权重；不重新训练、不改任何产物。"""
    folder = common.training_dir(group_id, seed)
    meta = json.loads((folder / "input.json").read_text(encoding="utf-8"))
    if meta["group_id"] != group_id or meta["seed"] != seed:
        raise ValueError(f"训练元数据不符：{folder}")
    _, _, part = common.parts(group_id)
    if meta["dataset_sha256"] != common.dataset_hash(part):
        raise ValueError(f"训练后数据已变化：{folder}")
    actual = folder / "train"
    if actual.resolve() != actual:
        raise ValueError(actual)
    rows = read_csv(actual / "results.csv")
    if [int(r["epoch"]) for r in rows] != list(range(1, 121)):
        raise RuntimeError(f"轮次不连续：{len(rows)}")
    hashes = {}
    for kind in common.KINDS:
        path = actual / "weights" / f"{kind}.pt"
        if not path.is_file():
            raise FileNotFoundError(path)
        verify_weight(path, group_id, kind)
        hashes[kind] = common.md5(path)
    save_json(folder / "trained.json", hashes)
    print("A05 训练核验完成（复用既有 120 轮产物）", common.label(group_id), seed, hashes, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=common.GROUPS)
    parser.add_argument("seed", type=int, choices=common.SEEDS_NEW)
    parser.add_argument("--finalize", action="store_true",
                        help="不训练，只核验已完成的 120 轮目录并补写 trained.json")
    args = parser.parse_args()
    if args.finalize:
        finalize_existing(args.group, args.seed)
    else:
        train(args.group, args.seed)
