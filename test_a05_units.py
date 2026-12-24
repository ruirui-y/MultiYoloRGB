"""A05 开跑前的只读自检：矩阵、数据、构建分支、通道顺序、旧测试产物。"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import PoseModel

import a05_common as c
from a03_fusion import SOURCES
from a04_fusion import split_input
from train_a04 import build, check_model
import train_a05


def ok(name, value):
    print(("PASS" if value else "FAIL"), name, flush=True)
    if not value:
        raise AssertionError(name)


def main():
    ok("矩阵 16 组且每组唯一", len(c.GROUPS) == 16 and len(set(c.GROUPS)) == 16)
    for part in c.DATA:
        ad = json.loads((c.A04_ROOT / "admission.json").read_text(encoding="utf-8"))
        import train_a04
        ok(f"{part} A02/A04 train+val 哈希未变", ad["data"][part] == train_a04.dataset_hash(part))
        h = c.dataset_hash(part)
        ok(f"{part} A05 三段数据哈希可读 {h[:8]}", len(h) == 64)
        counts = c.DATA[part][3]
        for split, size in counts.items():
            n = len(list((c.DATA[part][0] / "rgbd" / "images" / split).glob("*.png")))
            ok(f"{part}/{split} 张数 {n}", n == size)

    x = torch.randn(1, 4, 64, 64)
    rgb = x[:, [2, 1, 0]]
    for mode in ("early", "rgb", "gray4", "p4", "p3", "p5", "all", "gate"):
        y, side = split_input(x, mode)
        if mode == "early":
            ok("early BGRD→RGBD", y.shape[1] == 4 and torch.equal(y[:, :3], rgb) and torch.equal(y[:, 3:4], x[:, 3:4]))
        elif mode == "rgb":
            ok("rgb 只给 RGB", y.shape[1] == 3 and torch.equal(y, rgb) and side is None)
        elif mode == "gray4":
            gray = 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
            ok("gray4 只给亮度", y.shape[1] == 3 and side.shape[1] == 1 and torch.allclose(side, gray))
        else:
            ok(f"{mode} RGB+真实深度", y.shape[1] == 3 and torch.equal(side, x[:, 3:4]))

    cfg = {
        "nc": 1, "channels": 4, "kpt_shape": [7, 3],
        "backbone": None, "head": None,
    }
    # 直接用官方 yaml 检查各分支能否初始化；不训练、不写权重。
    for net in ("v11", "v8"):
        _, four = c.start_paths(net)
        for mode in (("rgb", "early", "p3", "gray4") if net == "v11" else ("rgb", "early", "gray4")):
            base = YOLO(str(four if mode == "early" else c.start_paths(net)[0]), task="pose")
            mcfg = base.model.yaml
            model = build(mcfg, base.model, 7, net, mode)
            if mode == "early":
                ok(f"{net} early 4ch", model.model[0].conv.in_channels == 4 and type(model.model[-1]).__name__ == "Pose")
            elif mode == "rgb":
                ok(f"{net} rgb 3ch", model.model[0].conv.in_channels == 3 and model.a04_mode == "rgb")
            else:
                expected_variant = "p4" if mode == "gray4" else mode
                ok(f"{net} {mode} 旁路", type(model.model[-1]).__name__ == "FusionPose"
                   and model.model[0].conv.in_channels == 3
                   and model.model[-1].fusion.variant == expected_variant)
            # 分类器 check_model 消费 group；手背组名要求 7 点且 RGBD 外部输入。
            c.check_a04_admission("hand")
            group = f"{mode}_{net}_hand"
            check_model(model, group)
            del model, base

    _, four = c.start_paths("v8")
    native = YOLO(str(four), task="pose").model
    ok("native 4ch 起点可加载并验结构",
       native.model[0].conv.in_channels == 4 and type(native).__name__ == "PoseModel"
       and type(native.model[-1]).__name__ == "Pose")
    del native

    for group in c.GROUPS:
        for seed in c.SEEDS_OLD:
            d = c.old_eval_dir(group, seed)
            ok(f"旧诊断产物 {group} s{seed} 存在 summary", (d / "summary.csv").is_file())
        ok(f"新目录空闲 {group}", not (c.TRAIN_ROOT / group).exists())

    print("A05 UNITS ALL PASS", flush=True)


if __name__ == "__main__":
    main()
