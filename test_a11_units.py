"""A11 单元自检：两个消融模块可构建、参数量合理、结构回读一致、前向形状正确。"""
from __future__ import annotations

import sys
import copy
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import PoseModel

import a06_rggate as a06
import a11_rg_ablate as ab
from a11_rg_ablate import RGGateAbsDepth, RGGateNoGate, check_model
from train_a11 import GROUPS, SEEDS_BY_GROUP


def main():
    assert len(GROUPS) == 5
    assert SEEDS_BY_GROUP["rggate_v8_abd_nogate"] == tuple(range(8))
    assert SEEDS_BY_GROUP["rggate_v8_abd_absdepth"] == tuple(range(8))
    for group in ("rgb_v11_hand", "early_v11_hand", "all_v11_hand"):
        assert SEEDS_BY_GROUP[group] == (8, 9, 10, 11)

    base = YOLO(str(Path("weights/yolov8n-pose.pt")), task="pose").model
    ref = sum(p.numel() for p in base.parameters())
    full = a06.RGGate(256)
    nogate = RGGateNoGate(256)
    absdepth = RGGateAbsDepth(256)
    print("参数基准", ref, "RGGate", sum(p.numel() for p in full.parameters()),
          "no_gate", sum(p.numel() for p in nogate.parameters()),
          "absdepth", sum(p.numel() for p in absdepth.parameters()))
    assert sum(p.numel() for p in absdepth.parameters()) == sum(p.numel() for p in full.parameters())
    assert sum(p.numel() for p in nogate.parameters()) < sum(p.numel() for p in full.parameters())

    p5 = torch.randn(1, 256, 20, 20)
    depth = torch.rand(1, 1, 640, 640)
    for name, module in (("nogate", nogate), ("absdepth", absdepth), ("full", full)):
        module.eval()
        with torch.no_grad():
            out = module(p5, depth)
        print(name, tuple(out.shape))
        assert out.shape == p5.shape and torch.isfinite(out).all()

    for kind, group in (("nogate", "rggate_v8_abd_nogate"), ("absdepth", "rggate_v8_abd_absdepth")):
        cfg = copy.deepcopy(base.yaml)
        cfg["channels"] = 3
        model = PoseModel(cfg, nc=1, ch=3, data_kpt_shape=[3, 3], verbose=False)
        model.load(base, verbose=False)
        model = ab.attach(model, "v8", kind)
        assert check_model(model, group)
        print(group, "attach/check OK", sum(p.numel() for p in model.parameters()))
    print("A11 UNITS PASS")


if __name__ == "__main__":
    main()
