"""A05 双骨干确认实验的共享定义：矩阵、起点、数据指纹与路径。

本文件不启动训练、不改动既有 A02/A04 产物。训练与评测分别由
`train_a05.py`、`eval_a05.py` 执行，汇总由 `collect_a05.py` 完成。
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import paths

REPO = Path(__file__).resolve().parent
TRAIN_ROOT = REPO / "runs" / "a05_train"
CONFIRM_ROOT = REPO / "runs" / "a05_confirm"
DIAG_ROOT = REPO / "runs" / "ch1_diag_test" / "raw"
A04_ROOT = REPO / "runs" / "a04"

SEEDS_OLD = (0, 1, 2)
SEEDS_NEW = (3, 4, 5, 6, 7)
SEEDS_ALL = SEEDS_OLD + SEEDS_NEW
KINDS = ("best", "last")

DATA = {
    "hand": (paths.HAND_BACK_ROOT / "datasets" / "hand_r2", 30, 7, {"train": 146, "val": 30, "test": 89}),
    "abd": (paths.ABDOMEN_ROOT / "datasets" / "abdomen_dataset", 20, 3, {"train": 93, "val": 20, "test": 20}),
}

# 用户确认的两个候选槽位：v11 只确认 p3，v8 只确认 early。
CONFIGS = (
    ("rgb", "v11"),
    ("early", "v11"),
    ("p3", "v11"),
    ("gray4", "v11"),
    ("rgb", "v8"),
    ("native", "v8"),
    ("early", "v8"),
    ("gray4", "v8"),
)

GROUPS = tuple(f"{mode}_{net}_{part}" for part in DATA for net in ("v11", "v8") for mode in (
    ("rgb", "early", "p3", "gray4") if net == "v11" else ("rgb", "native", "early", "gray4")
))
GROUP_IDS = GROUPS

# 用户口径里的名字：A02 原生 4 通道基准叫 early_v8_native。
LABEL_OVERRIDE = {
    "native_v8_hand": "early_v8_native_hand",
    "native_v8_abd": "early_v8_native_abd",
}


def label(group_id: str) -> str:
    return LABEL_OVERRIDE.get(group_id, group_id)


def parts(group_id: str):
    mode, net, part = group_id.split("_")
    return mode, net, part


def start_paths(net: str) -> tuple[Path, Path]:
    """返回（三通道官方起点，四通道官方起点）。"""
    prefix = {"v8": "yolov8n", "v11": "yolo11n"}[net]
    three = REPO / "weights" / f"{prefix}-pose.pt"
    four = REPO / "yolo11_4ch" / f"{prefix}-pose_4ch.pt"
    if not three.is_file() or not four.is_file():
        raise FileNotFoundError((three, four))
    return three, four


def weight_start(group_id: str) -> Path:
    mode, net, _ = parts(group_id)
    three, four = start_paths(net)
    # A04 的 rgb/p3/gray4 从三通道路径迁移；A04 early 和 A02 native 从四通道路径。
    return four if mode in ("early", "native") else three


def data_yaml(part: str) -> Path:
    return DATA[part][0] / "rgbd" / "data_rgbd.yaml"


def training_dir(group_id: str, seed: int) -> Path:
    return TRAIN_ROOT / group_id / f"s{seed}"


def test_dir(group_id: str, seed: int) -> Path:
    return TRAIN_ROOT / group_id / f"s{seed}" / "test"


def weights(group_id: str, seed: int, kind: str) -> Path:
    return training_dir(group_id, seed) / "train" / "weights" / f"{kind}.pt"


def old_eval_dir(group_id: str, seed: int) -> Path:
    mode, net, part = parts(group_id)
    if mode == "native":
        return DIAG_ROOT / "A02" / f"{part}_{net}_rgbd" / f"s{seed}"
    return DIAG_ROOT / "A04" / group_id / f"s{seed}"


def eval_dir(group_id: str, seed: int) -> Path:
    if seed in SEEDS_OLD:
        return old_eval_dir(group_id, seed)
    return test_dir(group_id, seed)


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def save_csv(path: Path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def dataset_hash(part: str, splits=("train", "val", "test")) -> str:
    """逐文件内容哈希；只收 PNG、标签齐全、无重名。"""
    root, _, _, counts = DATA[part]
    folder = root / "rgbd"
    seen = set()
    digest = hashlib.sha256()
    for split in splits:
        size = counts[split]
        images = sorted(p for p in (folder / "images" / split).iterdir() if p.is_file())
        if len(images) != size or any(p.suffix.lower() != ".png" for p in images):
            raise ValueError(f"{part} {split} 需要 {size} 张 PNG")
        for image in images:
            if image.stem in seen:
                raise ValueError(f"重复帧 {image}")
            seen.add(image.stem)
            lab = folder / "labels" / split / f"{image.stem}.txt"
            if not lab.is_file():
                raise FileNotFoundError(lab)
            digest.update(f"{split}/{image.name}:{md5(image)}:{md5(lab)}\n".encode())
    return digest.hexdigest()


def check_a04_admission(part: str):
    """确认 A04 数据哈希和既有准入记录未变，不改写记录。"""
    import train_a04

    record = json.loads((A04_ROOT / "admission.json").read_text(encoding="utf-8"))
    if record["groups"] != list(train_a04.GROUPS):
        raise RuntimeError("A04 准入组表已变")
    if record["data"].get(part) != train_a04.dataset_hash(part):
        raise RuntimeError(f"A04 train/val 数据已被改动：{part}")
    return record


def assert_full_hits(group_id: str, seed: int, kind: str, matched: int, total: int):
    _, _, part = parts(group_id)
    expected = DATA[part][3]["test"]
    if total != expected:
        raise ValueError(f"{label(group_id)} s{seed} {kind}: 测试帧数 {total} != {expected}")
    if matched != expected:
        raise ValueError(f"{label(group_id)} s{seed} {kind}: 未满命中 {matched}/{total}")


def is_close(a, b, tol=1e-9):
    return a is not None and b is not None and math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol)


def check_native_model(model, group_id: str):
    """A02 原生四通道路径：标准 PoseModel/Pose，无分流包装与旁路。"""
    _, _, part = parts(group_id)
    head = model.model[-1]
    expected_kpt = [7 if part == "hand" else 3, 3]
    if (type(model).__name__ != "PoseModel" or type(head).__name__ != "Pose"
            or model.model[0].conv.in_channels != 4
            or int(model.yaml.get("channels", 0)) != 4
            or list(head.kpt_shape) != expected_kpt):
        raise ValueError(f"原生 4ch 权重结构不符：{group_id}")
