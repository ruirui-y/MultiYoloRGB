"""A11 RG-Gate 最小消融：只替换 P5 融合模块，保持外部 4 通道接口不变。"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.head import Pose
from ultralytics.nn.tasks import PoseModel

from a03_fusion import SOURCES
from a06_rggate import GROUPS as A06_GROUPS
from a06_rggate import RGGate, RGGatePoseModel, depth_geometry

ABL_GROUPS = ("rggate_v8_abd_nogate", "rggate_v8_abd_absdepth")
NETS = ("v8", "v11")
PARTS = ("hand", "abd")
NOGATE_SCALE = 0.12


def _encoder(channels: int = 32) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, channels),
        nn.SiLU(),
        nn.Conv2d(channels, channels, 3, padding=1, bias=False),
        nn.GroupNorm(8, channels),
        nn.SiLU(),
    )


class RGGateNoGate(nn.Module):
    """去掉跨模态门控，保留同一深度几何编码器并用固定 g=0.12 缩放。"""

    def __init__(self, channels: int = 256):
        super().__init__()
        self.channels = int(channels)
        self.depth_encoder = _encoder()
        self.proj = nn.Conv2d(32, self.channels, 1, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        self.last_gate = None

    def forward(self, p5: torch.Tensor, real_d: torch.Tensor) -> torch.Tensor:
        geo = depth_geometry(real_d, tuple(p5.shape[-2:])).to(
            device=p5.device, dtype=self.proj.weight.dtype
        )
        z_d = self.depth_encoder(geo)
        g = torch.full(
            (1, 1, p5.shape[-2], p5.shape[-1]),
            NOGATE_SCALE,
            device=p5.device,
            dtype=self.proj.weight.dtype,
        )
        self.last_gate = g.detach().float()
        return p5 + g * self.proj(z_d)


class RGGateAbsDepth(RGGate):
    """不改编码器参数量，把 [rel_d,gx,gy] 换成原始绝对深度的三路复制。"""

    def forward(self, p5: torch.Tensor, real_d: torch.Tensor) -> torch.Tensor:
        abs_d = F.adaptive_avg_pool2d(real_d.float(), tuple(p5.shape[-2:])).to(
            device=p5.device, dtype=self.proj.weight.dtype
        )
        geo = abs_d.expand(-1, 3, -1, -1)
        z_d = self.depth_encoder(geo)
        rgb_s = self.rgb_s(p5)
        g = torch.sigmoid(self.gate(torch.cat((rgb_s, z_d), dim=1)))
        self.last_gate = g.detach().float()
        return p5 + g * self.proj(z_d)


def split_ablation(group: str):
    if group not in ABL_GROUPS:
        raise ValueError(f"不是 A11 消融组：{group}")
    kind = group.rsplit("_", 1)[-1]
    return "v8", "abd", kind


def attach(model, net: str, kind: str):
    """在官方 3 通道主干加载完成后挂载消融模块；外部仍是 4 通道 BGRD。"""
    head = model.model[-1]
    if kind not in ("nogate", "absdepth") or net not in NETS:
        raise ValueError(f"未知 A11 消融：{net} {kind}")
    if type(model) is not PoseModel or type(head) is not Pose:
        raise TypeError("A11 消融只支持未改造的 v8/v11 PoseModel")
    if tuple(head.f) != SOURCES[net] or head.stride.tolist() != [8, 16, 32] or head.end2end:
        raise ValueError(f"{net} Pose 层号、步长或头类型不符：{head.f}")
    if model.model[0].conv.in_channels != 3:
        raise ValueError("A11 消融主干起点必须是 3 通道")
    channels = [branch[0].conv.in_channels for branch in head.cv4]
    if channels[-1] != 256:
        raise ValueError(f"P5 输入通道应为 256，实际 {channels[-1]}")
    ref = next(head.parameters())
    with torch.random.fork_rng(devices=[]):
        gate = (RGGateNoGate(256) if kind == "nogate" else RGGateAbsDepth(256)).to(
            device=ref.device, dtype=ref.dtype
        )
    model.__class__ = RGGatePoseModel
    model.a06_net = net
    model.a11_ablation = kind
    model.rg_gate = gate.train(head.training)
    model.yaml = dict(model.yaml, channels=4)
    print(
        "[A11]", net, kind, "P5", channels[-1],
        "新增参数", sum(p.numel() for p in gate.parameters()), flush=True,
    )
    return model


def check_model(model, group: str):
    """回读权重时核验消融类别、P5 位置、通道和关键点数。"""
    net, part, kind = split_ablation(group)
    if not isinstance(model, RGGatePoseModel):
        raise ValueError(f"{group} 不是 RG-Gate 包装模型")
    head = model.model[-1]
    expected_kpt = [7 if part == "hand" else 3, 3]
    if (
        getattr(model, "a06_net", None) != net
        or getattr(model, "a11_ablation", None) != kind
        or tuple(head.f) != SOURCES[net]
        or head.stride.tolist() != [8, 16, 32]
        or head.end2end
        or list(head.kpt_shape) != expected_kpt
        or int(model.model[0].conv.in_channels) != 3
        or int(model.yaml.get("channels", 0)) != 4
    ):
        raise ValueError(f"{group} 权重结构或数据字段不符")
    gate = getattr(model, "rg_gate", None)
    expected = RGGateNoGate if kind == "nogate" else RGGateAbsDepth
    if not isinstance(gate, expected) or gate.channels != 256:
        raise ValueError(f"{group} 缺少 {kind} 模块或 P5 通道不符")
    return True
