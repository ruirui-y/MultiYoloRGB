"""A06 RG-Gate 单种子训练。外部 BGRD，内部 RGB 主干，只在 P5 融合实采深度几何。"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import platform
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer
from ultralytics.nn.tasks import PoseModel

import paths
from a06_rggate import GROUPS, attach, check_model
from collect_a021 import DATA, KINDS, REPO, SEEDS, manifest, read_csv
from train_a03 import OPTIONS as _A03_OPTIONS
from train_a03 import START, md5

ROOT = REPO / "runs" / "a06_rggate"
OPTIONS = dict(_A03_OPTIONS)
RGB = {"v8": "fce9c3a495cc42f597c8191798b1445b",
       "v11": "475cd7f66ff9f02e47cf6546bcab42a7"}
FILES = ("a06_rggate.py", "train_a06.py", "eval_a06.py", "test_a06_units.py", "test_all.py", "paths.py")


def fingerprint():
    return {name: md5(REPO / name) for name in FILES if (REPO / name).is_file()}


def dataset_hash(part):
    """只读取 train/val，按图与标签内容核对，防止训练期间数据被换。"""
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


def starts(group):
    mode, net, part = group.split("_")
    if mode != "rggate" or part not in ("hand", "abd"):
        raise ValueError(group)
    root, _, points = DATA[part]
    data = root / "rgbd" / "data_rgbd.yaml"
    cfg = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    expected = {"channels": 4, "kpt_shape": [points, 3], "nc": 1,
                "train": "images/train", "val": "images/val"}
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError(f"数据集配置不符：{data}")
    if Path(cfg["path"]).resolve() != (root / "rgbd").resolve():
        raise ValueError(f"数据集 path 不符：{data}")
    manifest(part)
    prefix = START[net][0]
    weight = REPO / "weights" / f"{prefix}-pose.pt"
    if md5(weight) != RGB[net]:
        raise ValueError(f"官方彩色起点指纹不符：{weight}")
    if ultralytics.__version__ != "8.4.175":
        raise ValueError(f"框架版本不符：{ultralytics.__version__}")
    return data, weight, points


def metadata(group, seed, digest):
    _, net, part = group.split("_")
    data, weight, points = starts(group)
    return dict(
        group=group, seed=seed, data=str(data), yaml_md5=md5(data),
        dataset_sha256=digest, weights=str(weight), start_md5=md5(weight),
        options=OPTIONS, code=fingerprint(), points=points,
        python=platform.python_version(), torch=str(torch.__version__),
        ultralytics=ultralytics.__version__,
    )


def build(cfg, weights, points, net, verbose=False):
    """先用官方 3 通道主干重建并迁移，再公开外部 4 通道接口。"""
    cfg = copy.deepcopy(cfg)
    if isinstance(cfg, dict):
        cfg["channels"] = 3
    model = PoseModel(cfg, nc=1, ch=3, data_kpt_shape=[points, 3], verbose=verbose)
    if weights is None:
        raise ValueError("不允许随机主干代替指定起点")
    model.load(weights, verbose=verbose)
    first = model.model[0].conv.weight
    if not torch.equal(first, weights.model[0].conv.weight.to(first)):
        raise ValueError("首层预训练权重未完整迁移")
    return attach(model, net)


def trainer_for(net):
    class A06Trainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.data["channels"] != 4 or self.data["nc"] != 1:
                raise ValueError("A06 只支持单类别四通道数据")
            model = build(cfg, weights, self.data["kpt_shape"][0], net, verbose)
            return self.set_model_names_for_load(model)
    return A06Trainer


def train(group, seed):
    mode, net, part = group.split("_")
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
        trainer=trainer_for(net), data=meta["data"], task="pose", seed=seed,
        project=str(folder), name="train", exist_ok=False, **OPTIONS,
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
        check_model(YOLO(str(path), task="pose").model, group)
        hashes[kind] = md5(path)
    (folder / "trained.json").write_text(json.dumps(hashes), encoding="utf-8")
    print("[A06] 训练完成", group, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    train(args.group, args.seed)
