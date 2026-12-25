"""A06：P5 实采深度几何 + 跨模态门控（RG-Gate），仅使用相机深度。

外部接口仍是 4 通道 BGRD：RGB 走原生 yolov8n/yolo11n 主干，P3/P4 原样，
只在 P5（v8 层 21 / v11 层 22）接入深度几何旁路。深度只根据实采
``real_d`` 计算相对深度和表面梯度，不使用生成深度、空洞掩码或 CA。
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.head import Pose
from ultralytics.nn.tasks import PoseModel

from a03_fusion import SOURCES

NETS = ("v8", "v11")
PARTS = ("hand", "abd")
GROUPS = tuple(f"rggate_{net}_{part}" for net in NETS for part in PARTS)


def _sobel_axes(device, dtype):
    """固定 3x3 Sobel 算子；不参与训练。"""
    kx = torch.tensor(
        [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]],
        device=device,
        dtype=dtype,
    ).view(1, 1, 3, 3)
    return kx, ky


def depth_geometry(real_d: torch.Tensor, out_hw: tuple[int, int]) -> torch.Tensor:
    """把实采深度变成距离无关的 [rel_d, gx, gy] 并下采样到 P5 尺寸。

    ``real_d`` 为归一化 BGRD 的第 4 路，形状 (B, 1, H, W)；0 表示空洞。
    几何图没有可学习参数，空洞像素与无有效支撑的梯度都置 0。
    """
    if real_d.ndim != 4 or real_d.shape[1] != 1:
        raise ValueError(f"real_d 形状应为 (B,1,H,W)，实际 {tuple(real_d.shape)}")
    dtype = real_d.dtype
    # FP16 的 409600 个像素直接求和会超过 65504，统计量先升到 FP32。
    x = real_d.float()
    valid_f = (x > 0).float()
    count = valid_f.sum(dim=(1, 2, 3), keepdim=True).clamp_min(1.0)
    mean = (x * valid_f).sum(dim=(1, 2, 3), keepdim=True) / count
    var = (((x - mean) * valid_f) ** 2).sum(dim=(1, 2, 3), keepdim=True) / count
    std = torch.sqrt(var)
    rel = ((x - mean) / (std + 1e-6)).clamp(-3.0, 3.0) / 3.0
    rel = (rel * valid_f).to(dtype)
    valid = valid_f.to(dtype)

    kx, ky = _sobel_axes(real_d.device, dtype)
    gx_raw = F.conv2d(rel, kx, padding=1)
    gy_raw = F.conv2d(rel, ky, padding=1)
    # 用有效邻域的 Sobel 权重和归一化，避免把 0 深度边界当成陡坡。
    support = F.conv2d(valid, kx.abs(), padding=1).clamp_min(1e-6)
    gx = gx_raw / support * valid
    gy = gy_raw / support * valid
    geometry = torch.cat((rel, gx, gy), dim=1)
    return F.adaptive_avg_pool2d(geometry, output_size=out_hw)


class RGGate(nn.Module):
    """P5 的轻量深度几何编码器与跨模态门控融合。"""

    def __init__(self, channels: int = 256):
        super().__init__()
        self.channels = int(channels)
        self.depth_encoder = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=1, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
        )
        self.proj = nn.Conv2d(32, channels, 1, bias=False)
        nn.init.normal_(self.proj.weight, mean=0.0, std=0.02)
        self.rgb_s = nn.Conv2d(channels, 32, 1, bias=False)
        self.gate = nn.Conv2d(64, 1, 1, bias=True)
        nn.init.constant_(self.gate.bias, -2.0)
        self.last_gate = None

    def forward(self, p5: torch.Tensor, real_d: torch.Tensor) -> torch.Tensor:
        geo = depth_geometry(real_d, tuple(p5.shape[-2:])).to(device=p5.device, dtype=self.proj.weight.dtype)
        z_d = self.depth_encoder(geo)
        rgb_s = self.rgb_s(p5)
        g = torch.sigmoid(self.gate(torch.cat((rgb_s, z_d), dim=1)))
        self.last_gate = g.detach().float()
        return p5 + g * self.proj(z_d)


class RGGatePoseModel(PoseModel):
    """外部 BGRD，内部 RGB 主干；只替换 P5 的融合入口。"""

    external_channels = 4

    def _predict_once(self, x, profile=False, embed=None):
        if profile or embed:
            raise NotImplementedError("A06 RG-Gate 只支持标准训练与推理")
        if x.ndim != 4 or x.shape[1] != 4 or not x.is_floating_point():
            raise ValueError("A06 需要归一化 BGRD 浮点张量")
        depth = x[:, 3:4]
        x = x[:, [2, 1, 0]]
        saved = []
        head = self.model[-1]
        for layer in self.model:
            if layer.f != -1:
                if isinstance(layer.f, int):
                    x = saved[layer.f]
                else:
                    x = [x if j == -1 else saved[j] for j in layer.f]
            if layer is head:
                features = list(x)
                features[-1] = self.rg_gate(features[-1], depth)
                return head(features)
            x = layer(x)
            saved.append(x if layer.i in self.save else None)
        raise RuntimeError("未找到 Pose 头")


def attach(model, net):
    """在预训练权重加载后挂接 P5 门控；不改变 P3/P4 和 Pose 头。"""
    head = model.model[-1]
    if type(model) is not PoseModel or type(head) is not Pose:
        raise TypeError("A06 只支持未改造的 v8/v11 Pose 模型")
    if tuple(head.f) != SOURCES[net] or head.stride.tolist() != [8, 16, 32] or head.end2end:
        raise ValueError(f"{net} Pose 层号、步长或头类型不符：{head.f}")
    if model.model[0].conv.in_channels != 3:
        raise ValueError("A06 主干起点必须是 3 通道")
    channels = [branch[0].conv.in_channels for branch in head.cv4]
    if channels[-1] != 256:
        raise ValueError(f"P5 输入通道应为 256，实际 {channels[-1]}")
    ref = next(head.parameters())
    with torch.random.fork_rng(devices=[]):
        gate = RGGate(channels[-1]).to(device=ref.device, dtype=ref.dtype)
    model.__class__ = RGGatePoseModel
    model.a06_net = net
    model.rg_gate = gate.train(head.training)
    model.yaml = dict(model.yaml, channels=4)
    added = sum(p.numel() for p in gate.parameters())
    print("[A06]", net, "P5", channels[-1], "channels=4外部", "新增参数", added, flush=True)
    return model


def check_model(model, group):
    """核验保存/加载后的 A06 结构与组名一致。"""
    if not isinstance(model, RGGatePoseModel):
        raise ValueError(f"{group} 不是 A06 模型")
    mode, net, part = group.split("_")
    if mode != "rggate" or net not in NETS or part not in PARTS:
        raise ValueError(f"未知 A06 组：{group}")
    head = model.model[-1]
    if (model.a06_net != net or tuple(head.f) != SOURCES[net]
            or head.stride.tolist() != [8, 16, 32] or head.end2end
            or list(head.kpt_shape) != [7 if part == "hand" else 3, 3]
            or model.model[0].conv.in_channels != 3
            or int(model.yaml.get("channels", 0)) != 4):
        raise ValueError(f"{group} 权重结构或数据字段不符")
    gate = getattr(model, "rg_gate", None)
    if not isinstance(gate, RGGate) or gate.channels != 256:
        raise ValueError(f"{group} 缺少 RG-Gate 或 P5 通道不符")
