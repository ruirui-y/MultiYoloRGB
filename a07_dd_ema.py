"""A07 极简快筛：Depth-Dropout 与 P5 EMA。

外部接口保持原生 4 通道 BGRD，第 4 路实采深度继续走 Conv0。
``dd25`` 只在训练前向按图以 0.25 概率把第 4 路整张置零；
``dd25_ema`` 在此基础上于 P5 送入 Pose head 前加一层 EMA。
"""
from __future__ import annotations

from itertools import product

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.head import Pose
from ultralytics.nn.tasks import PoseModel

from a03_fusion import SOURCES

NETS = ("v8", "v11")
MODES = ("dd25", "dd25_ema")
PARTS = ("hand", "abd")
GROUPS = tuple(f"{mode}_{net}_{part}" for mode, net, part in product(MODES, NETS, PARTS))

DROP_P = 0.25
EMA_FACTOR = 8
EMA_CHANNELS = 256


class EMA(nn.Module):
    """Efficient Multi-Scale Attention（通道分组的标准实现，factor=8）。

    计算统一在 FP32 下进行，输入/输出 dtype 保持不变；这样 FP16
    前向和反向都不会因为 softmax 或长距离矩阵乘产生 NaN。
    """

    def __init__(self, channels: int = EMA_CHANNELS, factor: int = EMA_FACTOR):
        super().__init__()
        if channels % factor:
            raise ValueError(f"channels={channels} 必须能被 factor={factor} 整除")
        self.channels = int(channels)
        self.groups = int(factor)
        self.group_channels = self.channels // self.groups
        self.agp = nn.AdaptiveAvgPool2d((1, 1))
        self.pool_h = nn.AdaptiveAvgPool2d((None, 1))
        self.pool_w = nn.AdaptiveAvgPool2d((1, None))
        self.gn = nn.GroupNorm(self.group_channels, self.group_channels)
        self.conv1x1 = nn.Conv2d(
            self.group_channels, self.group_channels, kernel_size=1, stride=1, padding=0
        )
        self.conv3x3 = nn.Conv2d(
            self.group_channels, self.group_channels, kernel_size=3, stride=1, padding=1
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.channels:
            raise ValueError(f"EMA 需要 (B,{self.channels},H,W)，实际 {tuple(x.shape)}")
        orig_dtype = x.dtype
        compute_dtype = (
            torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
        )

        def cast(tensor: torch.Tensor) -> torch.Tensor:
            return tensor.to(device=x.device, dtype=compute_dtype)

        xf = x.to(device=x.device, dtype=compute_dtype)
        b, c, h, w = xf.shape
        bg = b * self.groups
        group_x = xf.reshape(bg, self.group_channels, h, w)
        x_h = self.pool_h(group_x)
        x_w = self.pool_w(group_x).permute(0, 1, 3, 2)
        hw = F.conv2d(
            torch.cat((x_h, x_w), dim=2),
            cast(self.conv1x1.weight),
            cast(self.conv1x1.bias),
            stride=1,
            padding=0,
        )
        x_h, x_w = torch.split(hw, [h, w], dim=2)
        x1 = F.group_norm(
            group_x * x_h.sigmoid() * x_w.permute(0, 1, 3, 2).sigmoid(),
            self.gn.num_groups,
            cast(self.gn.weight),
            cast(self.gn.bias),
            self.gn.eps,
        )
        x2 = F.conv2d(
            group_x,
            cast(self.conv3x3.weight),
            cast(self.conv3x3.bias),
            stride=1,
            padding=1,
        )
        x11 = self.softmax(self.agp(x1).reshape(bg, self.group_channels, 1).permute(0, 2, 1))
        x12 = x2.reshape(bg, self.group_channels, -1)
        x21 = self.softmax(self.agp(x2).reshape(bg, self.group_channels, 1).permute(0, 2, 1))
        x22 = x1.reshape(bg, self.group_channels, -1)
        weights = (torch.matmul(x11, x12) + torch.matmul(x21, x22)).reshape(bg, 1, h, w)
        out = (group_x * weights.sigmoid()).reshape(b, c, h, w)
        return out.to(dtype=orig_dtype)


def apply_depth_dropout(x: torch.Tensor, p: float = DROP_P, training: bool = True) -> torch.Tensor:
    """只在训练时按每张图的独立随机数把第 4 路整张置零。"""
    if not training or p <= 0.0:
        return x
    if x.ndim != 4 or x.shape[1] != 4 or not x.is_floating_point():
        raise ValueError(f"A07 需要归一化 4 通道 BGRD，实际 {tuple(x.shape)}")
    keep = torch.rand(x.shape[0], device=x.device) >= p
    keep = keep.to(dtype=x.dtype).view(-1, 1, 1, 1)
    return torch.cat((x[:, :3], x[:, 3:4] * keep), dim=1)


class A07PoseModel(PoseModel):
    """原生 4 通道 PoseModel，仅增加训练期深度 dropout 与可选 P5 EMA。"""

    def _predict_once(self, x, profile=False, embed=None):
        # 只在训练前向做 Depth-Dropout；eval 分支不碰张量，推理延迟不变。
        if self.training and getattr(self, "a07_drop_p", 0.0) > 0.0:
            x = apply_depth_dropout(x, self.a07_drop_p, True)

        y, dt, embeddings = [], [], []
        embed = frozenset(embed) if embed else {-1}
        max_idx = max(embed)
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [
                    x if j == -1 else y[j] for j in m.f
                ]
            if profile:
                self._profile_one_layer(m, x, dt)
            x = m(x)
            if getattr(self, "a07_use_ema", False) and m.i == self.a07_ema_layer:
                x = self.a07_ema(x)
            y.append(x if m.i in self.save else None)
            if m.i in embed:
                embeddings.append(
                    F.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
                )
                if m.i == max_idx:
                    return torch.unbind(torch.cat(embeddings, 1), dim=0)
        return x


def _split_group(group: str):
    parts = group.rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"组名格式错误：{group}")
    mode, net, part = parts
    if mode not in MODES or net not in NETS or part not in PARTS:
        raise ValueError(f"未知 A07 组：{group}")
    return mode, net, part


def attach(model, group: str):
    """在权重加载后、创建优化器前挂接；不改变原生 Conv0 的 4 通道。"""
    mode, net, part = _split_group(group)
    head = model.model[-1]
    if type(model) is not PoseModel or type(head) is not Pose:
        raise TypeError("A07 只接收未改造的原生 PoseModel 与 Pose/Pose26 头")
    if tuple(head.f) != SOURCES[net] or head.stride.tolist() != [8, 16, 32]:
        raise ValueError(f"{group} 的 Pose 层号或步长不符：{head.f}")
    if getattr(head, "end2end", False):
        raise ValueError(f"{group} 不接受端到端 Pose26 头")
    if model.model[0].conv.weight.shape[1] != 4:
        raise ValueError(f"{group} 必须保留 4 通道 Conv0")

    if isinstance(model, A07PoseModel):
        raise ValueError("A07 模型已经挂接过，拒绝重复 attach")
    model.__class__ = A07PoseModel
    model.a07_mode = mode
    model.a07_net = net
    model.a07_part = part
    model.a07_drop_p = DROP_P
    model.a07_use_ema = mode == "dd25_ema"
    model.a07_ema_layer = 21 if net == "v8" else 22
    # 原生模型的 yaml 已经是 4 通道；显式写回，兼容 PyTorchBackend warmup。
    model.yaml = dict(model.yaml, channels=4)

    added = 0
    if model.a07_use_ema:
        ref = next(head.parameters())
        with torch.random.fork_rng(devices=[]):
            ema = EMA(EMA_CHANNELS, EMA_FACTOR).to(device=ref.device, dtype=ref.dtype)
        model.a07_ema = ema.train(head.training)
        added = sum(p.numel() for p in ema.parameters())
    else:
        model.a07_ema = None

    print(
        f"[A07] {group} 原生4ch Conv0 新增参数 {added} "
        f"(P5 层 {model.a07_ema_layer}, drop_p={DROP_P})",
        flush=True,
    )
    return model


def ema_parameters(model: nn.Module) -> int:
    """返回挂接后 EMA 子模块的参数量；dd25 为 0。"""
    ema = getattr(model, "a07_ema", None)
    return sum(p.numel() for p in ema.parameters()) if ema is not None else 0


def check_model(model, group: str):
    """核验保存/加载后的 A07 结构，防止把别的组或旧权重当成候选。"""
    mode, net, part = _split_group(group)
    if not isinstance(model, A07PoseModel):
        raise ValueError(f"{group} 不是 A07 模型")
    if (
        getattr(model, "a07_mode", None) != mode
        or getattr(model, "a07_net", None) != net
        or getattr(model, "a07_part", None) != part
        or getattr(model, "a07_drop_p", None) != DROP_P
    ):
        raise ValueError(f"{group} 的 A07 元数据不符")
    head = model.model[-1]
    expected_points = 7 if part == "hand" else 3
    if (
        model.model[0].conv.weight.shape[1] != 4
        or tuple(head.f) != SOURCES[net]
        or head.stride.tolist() != [8, 16, 32]
        or list(head.kpt_shape) != [expected_points, 3]
        or bool(getattr(head, "end2end", False))
    ):
        raise ValueError(f"{group} 权重结构与数据字段不符")
    if mode == "dd25_ema":
        ema = getattr(model, "a07_ema", None)
        if not isinstance(ema, EMA) or ema.channels != EMA_CHANNELS:
            raise ValueError(f"{group} 缺少 P5 EMA 或通道数不符")
        if getattr(model, "a07_ema_layer", None) != (21 if net == "v8" else 22):
            raise ValueError(f"{group} EMA 层号不符")
    elif getattr(model, "a07_ema", None) is not None:
        raise ValueError(f"{group} 为 dd25，却带有 EMA 子模块")
