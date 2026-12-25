"""A08 极简快筛：干净 4ch 实采 RGBD + 纯 P5 注意力。

不使用 Depth-Dropout，不改变输入张量；只在 P5 输出送入 Pose head 前
挂一个 EMA（复用 A07）或 SimAM（无参）注意力模块。
"""
from __future__ import annotations

from itertools import product

import torch
from torch import nn
from ultralytics.nn.modules.head import Pose
from ultralytics.nn.tasks import PoseModel

from a03_fusion import SOURCES
from a07_dd_ema import EMA, EMA_CHANNELS, EMA_FACTOR

NETS = ("v8", "v11")
MODES = ("ema_only", "simam_only")
PARTS = ("hand", "abd")
GROUPS = tuple(
    f"{mode}_{net}_{part}" for mode, net, part in product(MODES, NETS, PARTS)
)

SIMAM_LAMBDA = 1e-4
ATTN_CHANNELS = 256


class SimAM(nn.Module):
    """经典 SimAM（ICML 2021）：逐通道空间能量加权，无任何可训练参数。"""

    def __init__(self, e_lambda: float = SIMAM_LAMBDA):
        super().__init__()
        self.e_lambda = float(e_lambda)
        self.act = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"SimAM 需要 4D 特征，实际 {tuple(x.shape)}")
        orig_dtype = x.dtype
        compute_dtype = (
            torch.float32 if orig_dtype in (torch.float16, torch.bfloat16) else orig_dtype
        )
        xf = x.to(dtype=compute_dtype)
        _, _, h, w = xf.shape
        if h * w <= 1:
            return x
        n = h * w - 1
        mean = xf.mean(dim=(2, 3), keepdim=True)
        diff_sq = (xf - mean).pow(2)
        variance = diff_sq.sum(dim=(2, 3), keepdim=True) / n
        energy = diff_sq / (4.0 * (variance + self.e_lambda)) + 0.5
        out = xf * self.act(energy)
        return out.to(dtype=orig_dtype)


class A08PoseModel(PoseModel):
    """原生 4 通道 PoseModel；只在 P5 输出后插入一个注意力模块。"""

    def _predict_once(self, x, profile=False, embed=None):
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
            attn = getattr(self, "a08_attn", None)
            if attn is not None and m.i == self.a08_attn_layer:
                x = attn(x)
            y.append(x if m.i in self.save else None)
            if m.i in embed:
                embeddings.append(
                    nn.functional.adaptive_avg_pool2d(x, (1, 1)).squeeze(-1).squeeze(-1)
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
        raise ValueError(f"未知 A08 组：{group}")
    return mode, net, part


def attach(model, group: str):
    """在 4ch 权重加载后挂接 P5 注意力；输入通道与状态保持原生。"""
    mode, net, part = _split_group(group)
    head = model.model[-1]
    if type(model) is not PoseModel or type(head) is not Pose:
        raise TypeError("A08 只接收未改造的原生 PoseModel 与 Pose 头")
    if tuple(head.f) != SOURCES[net] or head.stride.tolist() != [8, 16, 32]:
        raise ValueError(f"{group} 的 Pose 层号或步长不符：{head.f}")
    if getattr(head, "end2end", False):
        raise ValueError(f"{group} 不接受端到端 Pose26 头")
    if model.model[0].conv.weight.shape[1] != 4:
        raise ValueError(f"{group} 必须保留 4 通道 Conv0")
    if isinstance(model, A08PoseModel):
        raise ValueError("A08 模型已经挂接过，拒绝重复 attach")

    model.__class__ = A08PoseModel
    model.a08_mode = mode
    model.a08_net = net
    model.a08_part = part
    model.a08_attn_layer = 21 if net == "v8" else 22
    model.yaml = dict(model.yaml, channels=4)

    ref = next(head.parameters())
    if mode == "ema_only":
        with torch.random.fork_rng(devices=[]):
            attn = EMA(EMA_CHANNELS, EMA_FACTOR).to(device=ref.device, dtype=ref.dtype)
    else:
        attn = SimAM(SIMAM_LAMBDA)
    model.a08_attn = attn.train(head.training)
    added = sum(p.numel() for p in attn.parameters())
    print(
        f"[A08] {group} 干净 4ch Conv0，P5 层 {model.a08_attn_layer} "
        f"挂接 {type(attn).__name__}，新增参数 {added}",
        flush=True,
    )
    return model


def attn_parameters(model: nn.Module) -> int:
    attn = getattr(model, "a08_attn", None)
    return sum(p.numel() for p in attn.parameters()) if attn is not None else 0


def check_model(model, group: str):
    """核验保存/加载后的 A08 结构，防止组别或注意力模块混用。"""
    mode, net, part = _split_group(group)
    if not isinstance(model, A08PoseModel):
        raise ValueError(f"{group} 不是 A08 模型")
    if (
        getattr(model, "a08_mode", None) != mode
        or getattr(model, "a08_net", None) != net
        or getattr(model, "a08_part", None) != part
        or getattr(model, "a08_attn_layer", None) != (21 if net == "v8" else 22)
    ):
        raise ValueError(f"{group} 的 A08 元数据不符")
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
    attn = getattr(model, "a08_attn", None)
    if mode == "ema_only":
        if not isinstance(attn, EMA) or attn.channels != EMA_CHANNELS:
            raise ValueError(f"{group} 缺少 EMA 或通道数不符")
        if attn_parameters(model) != 10368:
            raise ValueError(f"{group} EMA 参数量不符：{attn_parameters(model)}")
    else:
        if not isinstance(attn, SimAM) or attn.e_lambda != SIMAM_LAMBDA:
            raise ValueError(f"{group} 缺少 SimAM 或 e_lambda 不符")
        if attn_parameters(model) != 0:
            raise ValueError(f"{group} SimAM 应为 0 新增参数")
    if hasattr(model, "a07_drop_p") or hasattr(model, "a07_ema"):
        raise ValueError(f"{group} 混入了 A07 旧属性")
