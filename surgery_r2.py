r"""第二轮「模型缝合」用到的结构改动，全部集中在这一个文件里。

为什么单独一个文件：ultralytics 在 `Model.train()` 里会拿 `model.yaml` 重建一遍网络
（见 `ultralytics/engine/model.py` 的 `Model.train` 尾部），所以直接改 `YOLO(...).model`
会在训练开始时被丢掉。唯一稳的插入点是自定义 Trainer 的 `get_model()`：
它在 `setup_model()` 里被调用，早于 `build_optimizer()` 和 `ModelEMA()`，
所以在这个时间点加进去的层，优化器和 EMA 都认。

用法（由 train_r2.py 调，不直接跑）：

    python train_r2.py --surgery s6 ...

三种取值：
    none  不改，就是基准模型
    s5    深度通道可学习缩放，初值 1.0（对照组，见下面注释）
    s6    零门控深度支路，初值 0（真正加参数的版本）

术语：
    第 4 通道 = 深度通道。手背编码把 1100~1850mm 压成 1~254，0 表示这个像素测不到。
"""

import sys

import torch
import torch.nn as nn

from ultralytics.models.yolo.pose.train import PoseTrainer
from ultralytics.nn.modules.conv import Conv

sys.stdout.reconfigure(encoding="utf-8")


class DepthScale(nn.Module):
    """把 4 个输入通道各乘一个可学习系数，第 4 个（深度）从 1.0 开始。

    这是一个**对照组**，不是创新点，必须说清楚：

        输入 x 先乘系数 s 再进卷积，等价于把卷积权重的第 j 列乘 s_j。
        也就是说它没有增加任何表达能力，只是换了一种写法——
        它跑出来的成绩应该和基准几乎一样，用来证明"手术本身没把模型改坏"。

    之所以还是留着：论文里需要这样一个"改了但理论上等价"的对照，
    否则别人会问"你那点提升是不是只是重新参数化带来的"。
    """

    def __init__(self, base_conv, channels=4, depth_index=3, init=1.0):
        super().__init__()
        self.base = base_conv
        weight = torch.ones(channels)
        weight[depth_index] = init
        self.scale = nn.Parameter(weight.view(1, channels, 1, 1))

    @property
    def conv(self):
        # 兼容：项目里好几个脚本靠 model[0].conv.weight 判断输入通道数
        # （test_all.py、train_r2.py、zero_depth_input_weight.py 等）。
        # 套了包装层之后 .conv 不在了，用这个属性转发回原卷积，一处改完全兼容。
        return self.base.conv

    def forward(self, x):
        return self.base(x * self.scale)


class DepthGateConv(nn.Module):
    """第 0 层卷积外面套一层：原卷积的输出 + 门控 × 一条只看深度的支路。

    为什么这么设计：

        · 深度现在只从第 0 层的 4 个输入通道进来一次，之后 350 多层全当普通图片处理，
          深度信息在深层已经被稀释没了。第一轮实测过：把第 1 层输出乘 0.5，
          误差掉 14.9%；删掉任何一层直接全崩——说明网络自己没学会该给深度多少权重。
        · 这里让深度单独走一条 1→c2 的小卷积，再乘一个初值为 0 的门控加回去。
          初值 0 意味着**训练起点与基准模型完全等价**，模型是"从基准出发往上加"，
          不是"换了个模型重新学"。这样变差就是真没用，变好就是干净提升。
        · 门控是一个标量，训练中自己长出来，最后可以直接读数当结论：
          "网络给深度支路分配了多大的权重"。

    参数增量：`1×c2×3×3` 卷积 + `2×c2` 的 BN + 1 个门控标量。
    26 的 c2=16，也就是 144 + 32 + 1 = 177 个参数。
    """

    def __init__(self, base_conv, c2, kernel=3, stride=2, gate_init=0.0):
        super().__init__()
        self.base = base_conv
        # 只吃第 4 通道（深度），尺寸与主卷积对齐：640 进、320 出
        self.depth = Conv(1, c2, k=kernel, s=stride)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    @property
    def conv(self):
        # 同 DepthScale.conv：给 test_all.py 之类读 .conv 的脚本留个转发
        return self.base.conv

    def forward(self, x):
        out = self.base(x)
        # 取深度通道后单独提特征，再按门控加回去；门控为 0 时本层输出与基准逐位相同
        depth_feature = self.depth(x[:, 3:4])
        return out + self.gate.view(1, -1, 1, 1) * depth_feature


def _wrap_first_conv(model, kind):
    """把 model.model[0] 换成带手术的包装层，并把 ultralytics 需要的元数据原样抄过去。"""
    layers = model.model
    original = layers[0]
    channels_in = original.conv.weight.shape[1]
    channels_out = original.conv.weight.shape[0]

    if kind == "s5":
        wrapped = DepthScale(original, channels=channels_in, depth_index=3, init=1.0)
    elif kind == "s6":
        wrapped = DepthGateConv(original, c2=channels_out, kernel=3, stride=2, gate_init=0.0)
    else:
        raise ValueError(f"未知的 surgery: {kind}")

    # _predict_once 靠 i / f 决定这一层从谁那里拿输入、输出要不要存；
    # type 只用于打印网络结构表，np 是参数量，抄旧值即可（真参数量另算）
    for attr in ("i", "f", "type", "np"):
        if hasattr(original, attr):
            setattr(wrapped, attr, getattr(original, attr))
    layers[0] = wrapped
    return wrapped


def apply_surgery(model, kind):
    """在已建好的模型上做手术，返回一份可写进日志的说明。"""
    if kind in (None, "none"):
        return {"surgery": "none", "added_params": 0, "detail": "不改结构"}

    before = sum(p.numel() for p in model.parameters())
    wrapped = _wrap_first_conv(model, kind)
    after = sum(p.numel() for p in model.parameters())

    if kind == "s5":
        detail = "第 4 通道乘可学习系数，初值 1.0（数学上等价于缩放第 0 层权重第 4 列）"
    else:
        detail = f"第 0 层后加零门控深度支路，门控初值 {wrapped.gate.item():.1f}"

    return {
        "surgery": kind,
        "added_params": after - before,
        "total_params": after,
        "detail": detail,
        "first_layer": type(wrapped).__name__,
    }


def make_trainer(kind):
    """造一个绑定了某种手术的 PoseTrainer 子类。

    ultralytics 的 `Model.train()` 会调 `trainer.get_model(weights=..., cfg=...)` 重建网络，
    这是唯一能在"重建之后、建优化器之前"加层的钩子。
    """

    class SurgeryPoseTrainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            info = apply_surgery(model, kind)
            print(
                f"[surgery] {info['surgery']}: 新增参数 {info['added_params']:,}"
                f"，总参数 {info.get('total_params', 0):,} —— {info['detail']}"
            )
            return model

    return SurgeryPoseTrainer
