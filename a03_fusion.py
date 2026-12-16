"""A03：固定 RGBD 主干，在 Pose 入口对齐深度，不改第三方源码。"""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.head import Detect, Pose
from ultralytics.nn.tasks import PoseModel

LEVELS = {'p3': (0,), 'p4': (1,), 'p5': (2,), 'all': (0, 1, 2),
          'pose': (0, 1, 2), 'gate': (0, 1, 2)}
SOURCES = {'v8': (15, 18, 21), 'v11': (16, 19, 22)}


class DepthFusion(nn.Module):
    """按有效深度均值和非零占比提特征；三层共用编码器，各有一个零起步的投影。"""
    def __init__(self, variant, channels):
        super().__init__()
        self.variant = variant
        self.encoder = nn.Sequential(nn.Conv2d(2, 16, 3, padding=1, bias=False),
                                     nn.GroupNorm(4, 16), nn.SiLU(),
                                     nn.Conv2d(16, 16, 3, padding=1, bias=False),
                                     nn.GroupNorm(4, 16), nn.SiLU())
        self.projections = nn.ModuleDict()
        for level in LEVELS[variant]:
            proj = nn.Conv2d(16, channels[level], 1, bias=False)
            nn.init.zeros_(proj.weight)
            self.projections[str(level)] = proj
        if variant == 'gate':
            self.gate = nn.Conv2d(17, 1, 1)

    def forward(self, features, depth):
        out = list(features)
        valid = (depth > 0).to(depth.dtype)
        for name, project in self.projections.items():
            i = int(name)
            stride = 8 << i
            coverage = F.avg_pool2d(valid, stride)
            mean = F.avg_pool2d(depth, stride) / coverage.clamp_min(1.0 / stride ** 2)
            if mean.shape[-2:] != features[i].shape[-2:]:
                raise ValueError('深度池化尺寸与 Pose 输入不匹配')
            z = self.encoder(torch.cat((mean, coverage), dim=1))
            delta = project(z)
            if self.variant == 'gate':
                confidence = self.gate(torch.cat((z, coverage), dim=1)).sigmoid()
                delta = delta * coverage * confidence
            out[i] = features[i] + delta
        return out


class FusionPose(Pose):
    """沿用 Pose 的解码和损失接口。仅 pose 变体不让新增旁路直接进入框和分类头。"""
    def forward_head(self, x, box_head, cls_head, pose_head):
        features, depth = x
        fused = self.fusion(features, depth)
        if self.fusion.variant != 'pose':
            return super().forward_head(fused, box_head, cls_head, pose_head)
        preds = Detect.forward_head(self, features, box_head, cls_head)
        bs = features[0].shape[0]
        preds['kpts'] = torch.cat([pose_head[i](f).view(bs, self.nk, -1)
                                   for i, f in enumerate(fused)], dim=2)
        return preds


class FusionModel(PoseModel):
    """按 8.4.175 BaseModel 的路由取三层输出。深度随当前批传递，不缓存到模型或 EMA。"""
    def _predict_once(self, x, profile=False, embed=None):
        if profile or embed:
            raise NotImplementedError('A03 只支持标准训练和预测')
        if x.ndim != 4 or x.shape[1] != 4:
            raise ValueError('需要归一化的四通道 RGBD')
        depth = x[:, 3:4]
        saved = []
        head = self.model[-1]
        for layer in self.model:
            if layer.f != -1:
                if isinstance(layer.f, int):
                    x = saved[layer.f]
                else:
                    x = [x if j == -1 else saved[j] for j in layer.f]
            if layer is head:
                return head((x, depth))
            x = layer(x)
            saved.append(x if layer.i in self.save else None)
        raise RuntimeError('缺少 Pose 输出层')


def attach(model, net, variant):
    """原生模型已完成权重迁移，原位扩展为可序列化子类，保留原参数名和 stride。"""
    head = model.model[-1]
    if type(model) is not PoseModel or type(head) is not Pose or getattr(head, 'one2one_cv2', None) is not None:
        raise TypeError('仅支持未改造的 v8/11 Pose 非端到端预测头')
    if tuple(head.f) != SOURCES[net] or head.stride.tolist() != [8, 16, 32]:
        raise ValueError(f'{net} 层号或步长异常：{head.f}, {head.stride}')
    if model.model[0].conv.in_channels != 4:
        raise ValueError('权重起点不是 4 通道')
    channels = [branch[0].conv.in_channels for branch in head.cv4]
    ref = next(head.parameters())
    with torch.random.fork_rng(devices=[]):
        fusion = DepthFusion(variant, channels).to(ref)
    model.__class__ = FusionModel
    head.__class__ = FusionPose
    head.fusion = fusion.train(head.training)
    print('[A03]', net, variant, head.f, channels, '新增参数', sum(p.numel() for p in fusion.parameters()))
    return model
