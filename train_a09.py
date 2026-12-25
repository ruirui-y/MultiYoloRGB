"""A09：simam_only 补 seed 3~7，训练口径完全沿用 A08。"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer

from a08_p5_attn import attach, check_model
from collect_a021 import KINDS, REPO, manifest, read_csv
from train_a03 import OPTIONS, md5
from train_a08 import dataset_hash, inputs, metadata, trainer_for

ROOT = REPO / "runs" / "a09_simam_8seed"
A08_ROOT = REPO / "runs" / "a08_p5_attn"
SEEDS_OLD = (0, 1, 2)
SEEDS_NEW = (3, 4, 5, 6, 7)
SEEDS_ALL = SEEDS_OLD + SEEDS_NEW
GROUPS = tuple(
    f"simam_only_{net}_{part}" for net in ("v8", "v11") for part in ("hand", "abd")
)
TEST_COUNTS = {"hand": 89, "abd": 20}
FILES = (
    "a09_train.py",
    "train_a09.py",
    "eval_a09.py",
    "zero_a09.py",
    "run_a09_queue.py",
    "collect_a09.py",
    "a08_p5_attn.py",
    "a07_dd_ema.py",
    "a03_fusion.py",
    "train_a08.py",
    "eval_a08.py",
    "train_a03.py",
    "test_all.py",
)


def fingerprint():
    return {name: md5(REPO / name) for name in FILES if (REPO / name).is_file()}


def _check_group_seed(group: str, seed: int):
    if group not in GROUPS:
        raise ValueError(f"不是 A09 组：{group}")
    if seed not in SEEDS_NEW:
        raise ValueError(f"A09 只训练新种子 3~7：{seed}")


def metadata_a09(group: str, seed: int, digest: str):
    _check_group_seed(group, seed)
    meta = metadata(group, seed, digest)
    meta["code"] = fingerprint()
    meta["code_a08"] = {"a08_p5_attn.py": md5(REPO / "a08_p5_attn.py")}
    meta["stage"] = "A09"
    return meta


def trainer_for_a09(group: str):
    _check_group_seed(group, 3)

    class A09Trainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.data["channels"] != 4 or self.data["nc"] != 1:
                raise ValueError("A09 只支持单类别、原生四通道数据")
            model = super().get_model(cfg, weights, verbose)
            return attach(model, group)

    return A09Trainer


def train(group: str, seed: int):
    _check_group_seed(group, seed)
    _, _, part = group.rsplit("_", 2)
    digest = dataset_hash(part)
    meta = metadata_a09(group, seed, digest)
    folder = ROOT / group / f"s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "input.json").write_text(
        json.dumps(dict(meta, gpu=torch.cuda.get_device_name(0)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(meta, flush=True)

    model = YOLO(meta["weights"], task="pose")
    model.train(
        trainer=trainer_for_a09(group),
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
    print("[A09] 训练完成", group, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=SEEDS_NEW)
    args = parser.parse_args()
    train(args.group, args.seed)
