"""第一章 A04：外部统一 BGRD，内部显式区分彩色主干和深度旁路。"""
from itertools import product

import torch
from ultralytics.nn.modules.head import Pose
from ultralytics.nn.tasks import PoseModel

from a03_fusion import DepthFusion, FusionPose, SOURCES

MODES = ('rgb', 'early', 'p4', 'gray4', 'p3', 'p5', 'all', 'gate')
GROUPS = tuple('_'.join(t) for t in product(MODES, SOURCES, ('hand', 'abd')))


def split_input(x, mode):
    """OpenCV 四通道 PNG 在训练和预测时都保留 BGRD。第四路不能一起倒序。"""
    if x.ndim != 4 or x.shape[1] != 4 or not x.is_floating_point():
        raise ValueError('A04 需要归一化 BGRD 浮点张量')
    rgb = x[:, [2, 1, 0]]
    if mode == 'early':
        return torch.cat((rgb, x[:, 3:4]), 1), None
    if mode == 'rgb':
        return rgb, None
    if mode == 'gray4':
        gray = 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        return rgb, gray
    return rgb, x[:, 3:4]


class SplitPoseModel(PoseModel):
    """深度只随本批张量传入 Pose，避免给 EMA、深拷贝和序列化留下临时状态。"""
    external_channels = 4

    def _predict_once(self, x, profile=False, embed=None):
        x, side = split_input(x, self.a04_mode)
        if side is None:
            return super()._predict_once(x, profile, embed)
        if profile or embed:
            raise NotImplementedError('分流模型仅支持常规训练和推理')
        saved = []
        head = self.model[-1]
        for layer in self.model:
            if layer.f != -1:
                if isinstance(layer.f, int):
                    x = saved[layer.f]
                else:
                    x = [x if j == -1 else saved[j] for j in layer.f]
            if layer is head:
                return head((x, side))
            x = layer(x)
            saved.append(x if layer.i in self.save else None)
        raise RuntimeError('未找到 Pose 头')


def attach(model, net, mode):
    """在预训练权重加载后、创建优化器前挂接。保留原有层名和头部参数。"""
    head = model.model[-1]
    if mode not in MODES or type(model) is not PoseModel or type(head) is not Pose:
        raise ValueError('仅接收未改造的 v8/11 Pose 模型和 A04 模式')
    if tuple(head.f) != SOURCES[net] or head.stride.tolist() != [8, 16, 32] or head.end2end:
        raise ValueError(f'{net} Pose 层号、步长或头类型不符')
    if model.model[0].conv.in_channels != (4 if mode == 'early' else 3):
        raise ValueError('主干起点通道不符')
    added = 0
    if mode not in ('early', 'rgb'):
        channels = [branch[0].conv.in_channels for branch in head.cv4]
        with torch.random.fork_rng(devices=[]):
            fusion = DepthFusion('p4' if mode == 'gray4' else mode, channels).to(next(head.parameters()))
        head.__class__ = FusionPose
        head.fusion = fusion.train(head.training)
        added = sum(p.numel() for p in fusion.parameters())
    model.__class__ = SplitPoseModel
    model.a04_mode = mode
    model.a04_net = net
    # PyTorchBackend 用这里的值创建 warmup 张量，内部第一层仍可能只有三通道。
    model.yaml = dict(model.yaml, channels=4)
    print('[A04]', net, mode, '外部 BGRD，主干', model.model[0].conv.in_channels, '新增参数', added)
    return model


def check_model(model, group):
    mode, net, part = group.split('_')
    if not isinstance(model, SplitPoseModel) or (model.a04_mode, model.a04_net) != (mode, net):
        raise ValueError(f'权重与组名不符 {group}')
    head = model.model[-1]
    if (model.yaml['channels'] != 4 or tuple(head.f) != SOURCES[net]
            or list(head.kpt_shape) != [7 if part == 'hand' else 3, 3]
            or model.model[0].conv.in_channels != (4 if mode == 'early' else 3)):
        raise ValueError(f'权重通道、骨干或点数不符 {group}')
    if mode in ('rgb', 'early'):
        if type(head) is not Pose:
            raise ValueError('基准不允许附带旁路')
    elif not isinstance(head, FusionPose) or head.fusion.variant != ('p4' if mode == 'gray4' else mode):
        raise ValueError('旁路类型错误')
