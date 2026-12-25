"""A10 精准点杀：A03 all_v11 手背 + A06 RG-Gate v8 腹部，seed 3~7。"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import torch
import ultralytics
from ultralytics import YOLO

import a03_fusion  # noqa: F401
import a06_rggate  # noqa: F401
from a03_fusion import SOURCES
from a06_rggate import check_model as check_a06
from collect_a021 import DATA, KINDS, REPO, manifest, read_csv
from train_a03 import OPTIONS, START, trainer_for as a03_trainer_for, inputs as a03_inputs, md5
from train_a06 import dataset_hash, starts as a06_starts, trainer_for as a06_trainer_for

ROOT = REPO / "runs" / "a10_sprint"
GROUPS = ("all_v11_hand", "rggate_v8_abd")
SEEDS_NEW = (3, 4, 5, 6, 7)
TEST_COUNTS = {"hand": 89, "abd": 20}
FILES = (
    "a03_fusion.py",
    "a06_rggate.py",
    "train_a03.py",
    "train_a06.py",
    "train_a10.py",
    "eval_a10.py",
    "zero_a10.py",
    "run_a10_queue.py",
    "collect_a10.py",
    "test_all.py",
    "collect_a021.py",
    "paths.py",
)


def _check_group_seed(group: str, seed: int):
    if group not in GROUPS:
        raise ValueError(f"不是 A10 组：{group}")
    if seed not in SEEDS_NEW:
        raise ValueError(f"A10 只训练新种子 3~7：{seed}")


def fingerprint():
    return {name: md5(REPO / name) for name in FILES if (REPO / name).is_file()}


def metadata(group: str, seed: int):
    _check_group_seed(group, seed)
    if group == "all_v11_hand":
        data, weight = a03_inputs(group)
        digest = dataset_hash("hand")
        meta = dict(
            group=group,
            seed=seed,
            data=str(data),
            yaml_md5=md5(data),
            dataset_sha256=digest,
            weights=str(weight),
            start_md5=md5(weight),
            options=OPTIONS,
            points=DATA["hand"][2],
            stage="A10",
            code=fingerprint(),
            python=platform.python_version(),
            torch=str(torch.__version__),
            ultralytics=ultralytics.__version__,
        )
    else:
        data, weight, points = a06_starts(group)
        digest = dataset_hash("abd")
        meta = dict(
            group=group,
            seed=seed,
            data=str(data),
            yaml_md5=md5(data),
            dataset_sha256=digest,
            weights=str(weight),
            start_md5=md5(weight),
            options=OPTIONS,
            points=points,
            stage="A10",
            code=fingerprint(),
            python=platform.python_version(),
            torch=str(torch.__version__),
            ultralytics=ultralytics.__version__,
        )
    return meta


def train(group: str, seed: int):
    _check_group_seed(group, seed)
    meta = metadata(group, seed)
    folder = ROOT / group / f"s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "input.json").write_text(
        json.dumps(dict(meta, gpu=torch.cuda.get_device_name(0)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(meta, flush=True)

    model = YOLO(str(meta["weights"]), task="pose")
    if group == "all_v11_hand":
        trainer = a03_trainer_for("v11", "all")
    else:
        trainer = a06_trainer_for("v8")
    model.train(
        trainer=trainer,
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
        if group == "all_v11_hand":
            head = restored.model[-1]
            fusion = getattr(head, "fusion", None)
            if (
                fusion is None
                or fusion.variant != "all"
                or tuple(head.f) != SOURCES["v11"]
                or list(head.kpt_shape) != [7, 3]
            ):
                raise RuntimeError(f"A03 all_v11 回读不匹配：{path}")
        else:
            check_a06(restored, group)
        hashes[kind] = md5(path)
    (folder / "trained.json").write_text(json.dumps(hashes), encoding="utf-8")
    print("[A10] 训练完成", group, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=SEEDS_NEW)
    args = parser.parse_args()
    train(args.group, args.seed)
