# -*- coding: utf-8 -*-
r"""S8（DH-CA）参数明账：6,944 个新增参数到底加在哪几个张量上。

论文里写"+6,944 参数（+0.24%）"必须能拆开给人看，所以这里直接按
`s8_dh_ca.py` 的真实模块结构建一遍两个注意力层（层 16 用 64 通道、
层 19 用 128 通道），逐个张量数参数量，落盘 CSV 备查：

    runs/r2_eval/s8_param_ledger.csv

统计口径：只算可训练参数（`p.requires_grad`），与 `model_cost.csv` 里
`params_delta = 6,944` 对得上。

用法：
    .venv/Scripts/python.exe s8_param_ledger.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import torch
import torch.nn as nn

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

from s8_dh_ca import DepthHoleCoordAttnWrapper  # noqa: E402  （模块定义以 s8_dh_ca.py 为准）

LAYERS = [("层16 (P3)", 64), ("层19 (P4)", 128)]


def count(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def main() -> None:
    rows = []
    total = 0
    for name, feat_ch in LAYERS:
        wrapper = DepthHoleCoordAttnWrapper(nn.Identity(), nn.Identity(), feat_ch, reduction=8)
        shared_conv = count(wrapper.conv_shared[0])      # 1×1 共享卷积（5→16，无 bias）
        shared_bn = count(wrapper.conv_shared[1])        # 跟着的 BatchNorm2d(16)
        conv_h = count(wrapper.conv_h)
        conv_w = count(wrapper.conv_w)
        alpha = int(wrapper.alpha.numel())               # alpha 直接是 nn.Parameter，不是模块
        subtotal = shared_conv + shared_bn + conv_h + conv_w + alpha
        total += subtotal
        rows += [
            (name, feat_ch, "conv_shared[0] 1x1 Conv(5->16, 无 bias)", shared_conv),
            (name, feat_ch, "conv_shared[1] BatchNorm2d(16)", shared_bn),
            (name, feat_ch, "conv_h 1x1 Conv(16->%d, 带 bias)" % feat_ch, conv_h),
            (name, feat_ch, "conv_w 1x1 Conv(16->%d, 带 bias)" % feat_ch, conv_w),
            (name, feat_ch, "alpha 每通道一个可学缩放", alpha),
            (name, feat_ch, "小计", subtotal),
        ]

    base = 2_914_908        # E120 训练后的 7 关键点模型参数量（model_cost.csv）
    out_dir = REPO / "runs" / "r2_eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "s8_param_ledger.csv"
    with open(out_path, "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["layer", "feat_ch", "component", "params"])
        for layer, ch, component, value in rows:
            writer.writerow([layer, ch, component, value])
        writer.writerow(["合计", "", "两个尺度相加（S8 新增参数）", total])
        writer.writerow(["合计", "", "E120 基准参数量", base])
        writer.writerow(["合计", "", "新增占基准百分比", f"{total / base * 100:.4f}"])
        writer.writerow(["合计", "", "S8 总参数量", base + total])

    for layer, ch, component, value in rows:
        print("%-10s %4dch  %-40s %6d" % (layer, ch, component, value))
    print("合计 %d 参数，占 %d 的 %.4f%%；S8 总参数 %d" % (total, base, total / base * 100, base + total))
    print("已写出：%s" % out_path)


if __name__ == "__main__":
    main()
