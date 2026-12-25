"""A11 单次训练：v8 RG-Gate 消融 8 种子 + v11 三组补 8~11 共 12 种子。"""
from __future__ import annotations

import argparse
import copy
import json
import platform
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer
from ultralytics.nn.tasks import PoseModel

import a11_rg_ablate as ab
from a03_fusion import SOURCES
from a03_fusion import attach as a03_attach
from train_a03 import OPTIONS, START, md5, trainer_for as a03_trainer_for
from train_a04 import RGB as A04_RGB
from train_a04 import check_model as a04_check
from train_a04 import trainer_for as a04_trainer_for
from train_a06 import dataset_hash
from collect_a021 import DATA, KINDS, REPO, manifest, read_csv

ROOT = REPO / "runs" / "a11_ch1_freeze"
V11_GROUPS = ("rgb_v11_hand", "early_v11_hand", "all_v11_hand")
GROUPS = tuple(ab.ABL_GROUPS) + V11_GROUPS
ABL_SEEDS = tuple(range(8))
V11_SEEDS = (8, 9, 10, 11)
SEEDS_BY_GROUP = {g: ABL_SEEDS for g in ab.ABL_GROUPS}
SEEDS_BY_GROUP.update({g: V11_SEEDS for g in V11_GROUPS})


def fingerprint():
    names = (
        "a11_rg_ablate.py", "train_a11.py", "eval_a11.py", "run_a11_queue.py",
        "collect_a11.py", "bench_a11.py", "test_a11_units.py",
        "a06_rggate.py", "a03_fusion.py", "a04_fusion.py", "train_a03.py",
        "train_a04.py", "train_a06.py", "test_all.py", "paths.py",
    )
    return {n: md5(REPO / n) for n in names if (REPO / n).is_file()}


def parse_group(group: str):
    if group in ab.ABL_GROUPS:
        net, part, kind = ab.split_ablation(group)
        return "ablation", net, part, kind
    if group in V11_GROUPS:
        mode, net, part = group.split("_")
        return mode, net, part, None
    raise ValueError(f"未知 A11 组：{group}")


def data_and_start(group: str):
    mode, net, part, kind = parse_group(group)
    root, _, points = DATA[part]
    data = root / "rgbd" / "data_rgbd.yaml"
    cfg = yaml.safe_load(data.read_text(encoding="utf-8-sig"))
    expected = {"channels": 4, "kpt_shape": [points, 3], "nc": 1,
                "train": "images/train", "val": "images/val"}
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError(f"{group} 数据集配置不符：{data}")
    if Path(cfg["path"]).resolve() != (root / "rgbd").resolve():
        raise ValueError(f"{group} 数据集 path 不符：{data}")
    manifest(part)
    prefix = START[net][0]
    if mode == "ablation" or mode == "rgb":
        weight = REPO / "weights" / f"{prefix}-pose.pt"
        expected_md5 = A04_RGB[net]
    else:  # early / all，均从官方 4 通道起点开始
        weight = REPO / "yolo11_4ch" / f"{prefix}-pose_4ch.pt"
        expected_md5 = START[net][1]
    if md5(weight) != expected_md5:
        raise ValueError(f"{group} 起点指纹不符：{weight}")
    if ultralytics.__version__ != "8.4.175":
        raise ValueError(f"框架版本不符：{ultralytics.__version__}")
    return data, weight, points, net, part, mode, kind


def metadata(group: str, seed: int, digest: str):
    data, weight, points, net, part, mode, kind = data_and_start(group)
    return {
        "group": group, "seed": seed, "stage": "A11",
        "mode": mode, "net": net, "part": part, "kind": kind,
        "data": str(data), "yaml_md5": md5(data), "dataset_sha256": digest,
        "weights": str(weight), "start_md5": md5(weight), "points": points,
        "options": OPTIONS, "python": platform.python_version(),
        "torch": str(torch.__version__), "ultralytics": ultralytics.__version__,
        "code": fingerprint(),
    }


def build_ablation(cfg, weights, points, net, kind, verbose=False):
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
    return ab.attach(model, net, kind)


def trainer_for_ablation(net: str, kind: str, points: int):
    class A11AblTrainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.data["channels"] != 4 or self.data["nc"] != 1:
                raise ValueError("A11 消融只支持单类别四通道数据")
            model = build_ablation(cfg, weights, points, net, kind, verbose)
            return self.set_model_names_for_load(model)
    return A11AblTrainer


def verify_weights(group: str, path: Path, net: str, mode: str):
    restored = YOLO(str(path), task="pose").model
    if mode == "ablation":
        ab.check_model(restored, group)
    elif mode == "all":
        head = restored.model[-1]
        fusion = getattr(head, "fusion", None)
        if (fusion is None or fusion.variant != "all"
                or tuple(head.f) != SOURCES[net]
                or list(head.kpt_shape) != [7, 3]):
            raise RuntimeError(f"A11 all 回读不匹配：{path}")
    else:
        a04_check(restored, group)


def train(group: str, seed: int):
    if group not in GROUPS:
        raise ValueError(f"未知 A11 组：{group}")
    allowed = SEEDS_BY_GROUP[group]
    if seed not in allowed:
        raise ValueError(f"A11 只训练 {group} 的 seeds {allowed}：{seed}")
    data, weight, points, net, part, mode, kind = data_and_start(group)
    digest = dataset_hash(part)
    meta = metadata(group, seed, digest)
    folder = ROOT / group / f"s{seed}"
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "input.json").write_text(
        json.dumps(dict(meta, gpu=torch.cuda.get_device_name(0)), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(meta, flush=True)
    model = YOLO(str(weight), task="pose")
    if mode == "ablation":
        trainer = trainer_for_ablation(net, kind, points)
    elif mode == "rgb" or mode == "early":
        trainer = a04_trainer_for(net, mode)
    else:
        trainer = a03_trainer_for(net, "all")
    model.train(
        trainer=trainer, data=str(data), task="pose", seed=seed,
        project=str(folder), name="train", exist_ok=False, **OPTIONS,
    )
    actual = Path(model.trainer.save_dir).resolve()
    print("实际训练目录", actual, flush=True)
    if actual != (folder / "train").resolve():
        raise RuntimeError(f"训练目录发生变化：{actual}")
    rows = read_csv(actual / "results.csv")
    if [int(r["epoch"]) for r in rows] != list(range(1, 121)):
        raise RuntimeError(f"未完整记录 1 至 120 轮：{len(rows)}")
    hashes = {}
    for kind_name in KINDS:
        path = actual / "weights" / f"{kind_name}.pt"
        verify_weights(group, path, net, mode)
        hashes[kind_name] = md5(path)
    (folder / "trained.json").write_text(json.dumps(hashes), encoding="utf-8")
    print("[A11] 训练完成", group, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int)
    args = parser.parse_args()
    train(args.group, args.seed)
