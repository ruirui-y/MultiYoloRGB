"""A08 单种子训练：干净 4 通道 RGBD + P5 EMA / SimAM。"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer

from a08_p5_attn import (
    EMA_CHANNELS,
    EMA_FACTOR,
    GROUPS,
    SIMAM_LAMBDA,
    attach,
    check_model,
)
from collect_a021 import DATA, KINDS, REPO, SEEDS, manifest, read_csv
from train_a03 import OPTIONS, START, md5

ROOT = REPO / "runs" / "a08_p5_attn"
FILES = (
    "a08_p5_attn.py",
    "a07_dd_ema.py",
    "train_a08.py",
    "eval_a08.py",
    "test_a08_units.py",
    "test_all.py",
    "paths.py",
)


def fingerprint():
    return {name: md5(REPO / name) for name in FILES if (REPO / name).is_file()}


def dataset_hash(part: str):
    """只读取 train/val，按图像和标签内容核对，防止训练期间数据被换。"""
    root, val_count, _ = DATA[part]
    folder = root / "rgbd"
    train_count = {"hand": 146, "abd": 93}[part]
    seen = set()
    digest = hashlib.sha256()
    for split, size in (("train", train_count), ("val", val_count)):
        images = sorted(p for p in (folder / "images" / split).iterdir() if p.is_file())
        if len(images) != size or any(p.suffix.lower() != ".png" for p in images):
            raise ValueError(f"{part} {split} 需要 {size} 张 PNG")
        for image in images:
            if image.stem in seen:
                raise ValueError(f"重复帧：{image}")
            seen.add(image.stem)
            label = folder / "labels" / split / f"{image.stem}.txt"
            if not label.is_file():
                raise FileNotFoundError(label)
            digest.update(f"{split}/{image.name}:{md5(image)}:{md5(label)}\n".encode())
    return digest.hexdigest()


def inputs(group: str):
    mode, net, part = group.rsplit("_", 2)
    if mode not in ("ema_only", "simam_only") or net not in ("v8", "v11") or part not in ("hand", "abd"):
        raise ValueError(group)
    root, _, points = DATA[part]
    data = root / "rgbd" / "data_rgbd.yaml"
    cfg = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    expected = {
        "channels": 4,
        "kpt_shape": [points, 3],
        "nc": 1,
        "train": "images/train",
        "val": "images/val",
    }
    if any(cfg.get(key) != value for key, value in expected.items()):
        raise ValueError(f"数据集配置不符：{data}")
    if Path(cfg["path"]).resolve() != (root / "rgbd").resolve():
        raise ValueError(f"数据集 path 不符：{data}")
    manifest(part)
    prefix, expected_md5 = START[net]
    weight = REPO / "yolo11_4ch" / f"{prefix}-pose_4ch.pt"
    if md5(weight) != expected_md5:
        raise ValueError(f"原生 4 通道起点指纹不符：{weight}")
    if ultralytics.__version__ != "8.4.175":
        raise ValueError(f"框架版本不符：{ultralytics.__version__}")
    return data, weight, points


def metadata(group: str, seed: int, digest: str):
    mode, net, part = group.rsplit("_", 2)
    data, weight, points = inputs(group)
    return {
        "group": group,
        "mode": mode,
        "backbone": net,
        "part": part,
        "seed": seed,
        "data": str(data),
        "yaml_md5": md5(data),
        "dataset_sha256": digest,
        "weights": str(weight),
        "start_md5": md5(weight),
        "points": points,
        "options": OPTIONS,
        "clean_4ch": True,
        "depth_dropout": None,
        "ema_factor": EMA_FACTOR if mode == "ema_only" else None,
        "ema_channels": EMA_CHANNELS if mode == "ema_only" else None,
        "simam_lambda": SIMAM_LAMBDA if mode == "simam_only" else None,
        "code": fingerprint(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "ultralytics": ultralytics.__version__,
    }


def trainer_for(group: str):
    mode, net, part = group.rsplit("_", 2)

    class A08Trainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.data["channels"] != 4 or self.data["nc"] != 1:
                raise ValueError("A08 只支持单类别、原生四通道数据")
            model = super().get_model(cfg, weights, verbose)
            return attach(model, group)

    return A08Trainer


def train(group: str, seed: int):
    mode, net, part = group.rsplit("_", 2)
    digest = dataset_hash(part)
    meta = metadata(group, seed, digest)
    folder = ROOT / group / f"s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "input.json").write_text(
        json.dumps(dict(meta, gpu=torch.cuda.get_device_name(0)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(meta, flush=True)

    model = YOLO(meta["weights"], task="pose")
    model.train(
        trainer=trainer_for(group),
        data=meta["data"],
        task="pose",
        seed=seed,
        project=str(folder),
        name="train",
        exist_ok=False,
        **OPTIONS,
    )
    actual = Path(model.trainer.save_dir).resolve()
    print("实际训练目录", actual, flush=True)
    if actual != (folder / "train").resolve():
        raise RuntimeError(f"训练目录发生变化：{actual}")
    rows = read_csv(actual / "results.csv")
    if [int(r["epoch"]) for r in rows] != list(range(1, 121)):
        raise RuntimeError("未完整记录 1 至 120 轮")
    hashes = {}
    for kind in KINDS:
        path = actual / "weights" / f"{kind}.pt"
        restored = YOLO(str(path), task="pose").model
        check_model(restored, group)
        hashes[kind] = md5(path)
    (folder / "trained.json").write_text(json.dumps(hashes), encoding="utf-8")
    print("[A08] 训练完成", group, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    train(args.group, args.seed)
