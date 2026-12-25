"""A10 推理期深度置零：新 10 个 last.pt + 补旧 A03 all_v11_hand seeds 0~2。

旧 A06 rggate_v8_abd 的 seeds 0~2 zero_eval 已存在，由 collect_a10 直接复用。
"""
from __future__ import annotations

import argparse
import json

import a03_fusion  # noqa: F401
import a06_rggate  # noqa: F401
from collect_a021 import DATA, REPO
from train_a03 import md5
from train_a10 import GROUPS, ROOT, SEEDS_NEW, TEST_COUNTS
from eval_a10 import run_test_all, verify_trained

ALL_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)


def old_a03_weight(seed: int):
    base = REPO / "runs" / "a03" / "all_v11_hand" / f"s{seed}"
    meta = json.loads((base / "input.json").read_text(encoding="utf-8"))
    if meta.get("group") != "all_v11_hand" or meta.get("seed") != seed:
        raise ValueError(f"旧 A03 元数据不符：{base}")
    hashes = json.loads((base / "trained.json").read_text(encoding="utf-8"))
    path = base / "train" / "weights" / "last.pt"
    if not path.is_file() or md5(path) != hashes.get("last"):
        raise ValueError(f"旧 A03 权重缺失或指纹不符：{path}")
    return path


def run(group: str, seed: int):
    part = group.rsplit("_", 1)[-1]
    root, _, points = DATA[part]
    expected = TEST_COUNTS[part]
    if seed in (0, 1, 2):
        if group != "all_v11_hand":
            raise ValueError("A06 rggate_v8_abd 旧 seeds 0~2 的 zero_eval 已存在，复用原目录")
        weight = old_a03_weight(seed)
        dest = ROOT / "old_zero" / "all_v11_hand" / f"s{seed}"
    else:
        verify_trained(group, seed)
        weight = ROOT / group / f"s{seed}" / "train" / "weights" / "last.pt"
        dest = ROOT / group / f"s{seed}" / "zero_eval"
    run_test_all(
        group,
        root,
        points,
        expected,
        [weight],
        ("last",),
        dest,
        zero=True,
    )
    print("A10 零深度评测通过", group, seed, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=ALL_SEEDS)
    args = parser.parse_args()
    run(args.group, args.seed)
