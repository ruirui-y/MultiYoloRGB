r"""S8 = DH-CA（无污染双深度 · 洞掩码坐标注意力）。

S7 复盘出来的两个病灶，S8 各针对一个：

    病灶 1：S7 的第 0 层把 fused_d 送进了 conv0 —— 入口就被生成深度污染，
            seed 2 的 mean_g_hole 飙到 0.2345，把预训练 Stem 带偏。
    S8 做法：CleanStemCacheWrapper 只把 [B,G,R,real_d] 送进原 conv0，
            与 E120 逐位相同；fused_d 与洞掩码只作为"先验"暂存在属性里，
            绝不进 Stem。0 新增参数。

    病灶 2：S7 用 4 个卷积（3→16→16→32→64）造深度金字塔，78,305 个随机
            新参数压在 146 张图上，方差炸（0.0053 / 0.0046 vs E120 的 0.000374）。
    S8 做法：深度下采样只用 F.adaptive_avg_pool2d（0 参数），
            在 P3/P4 用坐标注意力（Coordinate Attention）把先验变成
            每个通道、每个位置的倍率，再乘回主特征。倍率被 tanh 夹在
            [0.75, 1.25]，初值温和、梯度不为 0。

三件事（全部集中在本文件，不碰 train_r2.py / test_all.py / 已有数据集 / s7_*.py）：

    1. 5 通道在线 Dataset：与 S7 完全相同的读法与 resize 逻辑（复用同一份实现体）。
    2. 网络结构：
       (A) CleanStemCacheWrapper 包第 0 层：只吃 4 通道，缓存 3 通道先验
       (B) DepthHoleCoordAttnWrapper 包第 16 层（P3, stride 8）与
           第 19 层（P4, stride 16）：零参数下采样 + 坐标注意力 + 有界残差
    3. 5 项强制单元测试（见 test_s8_units.py），全 PASS 才允许开训。

模块名很重要：checkpoint 用 pickle 存了这些类，评测时必须能 import 本模块。

术语：
    real_d  = hand_r2 第 4 通道（原生 npy 编码，0=洞）
    fused_d = hand_r2_fuse 第 4 通道（洞里换成对齐后的生成深度）
    hole    = 洞掩码，real_d == 0 的地方
    prior   = cat([real_d, fused_d, hole]) 3 通道先验，只在层 16/19 用
"""

import math
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
SIBLING = REPO.parent
# 两套数据集的 images 根目录（stem 一一对应，89 帧 test 已核全部同名）
FUSE_IMAGES = SIBLING / "Resource" / "hand_back" / "datasets" / "hand_r2_fuse" / "rgbd" / "images"

from ultralytics import YOLO  # noqa: E402,F401
from ultralytics.data.loaders import LoadPilAndNumpy  # noqa: E402
from ultralytics.models.yolo.pose.train import PoseTrainer  # noqa: E402


# ============================================================ 0. 推理管线补丁
# ultralytics 的 numpy 推理入口（LoadPilAndNumpy._single_check）最后一行是
# `np.ascontiguousarray(im[..., :3])`：只要图不是 3 通道就硬砍前 3 层。
# S8 需要 5 通道，所以这里只对「5 通道 numpy」原样放行，其它分支一律走原实现，
# 4 通道/3 通道的老模型完全不受影响。
_ORIG_SINGLE_CHECK = LoadPilAndNumpy._single_check


def _s8_single_check(im, channels=3):
    if isinstance(im, np.ndarray) and im.ndim == 3 and im.shape[2] == 5:
        return im
    return _ORIG_SINGLE_CHECK(im, channels)


LoadPilAndNumpy._single_check = staticmethod(_s8_single_check)


# ============================================================ 1. 5 通道在线 Dataset
def s8_load_image(self, i, rect_mode=True, resize_short=False):
    """替换 YOLODataset.load_image：在线拼 5 通道，其余 resize 逻辑照抄 ultralytics。"""
    f = self.im_files[i]
    stem = Path(f).stem
    split = Path(f).parent.name  # train / val

    im4 = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)          # B,G,R,real_d
    fuse_path = FUSE_IMAGES / split / (stem + ".png")
    imf = cv2.imread(str(fuse_path), cv2.IMREAD_UNCHANGED)  # B,G,R,fused_d
    if im4 is None or imf is None:
        raise FileNotFoundError(f"S8 读图失败: {f} 或 {fuse_path}")
    if im4.ndim != 3 or im4.shape[2] != 4 or imf.ndim != 3 or imf.shape[2] != 4:
        raise ValueError(f"S8 需要两张 4 通道图: {im4.shape} / {imf.shape}")

    fused_d = imf[:, :, 3]
    im = np.dstack([im4[:, :, 0], im4[:, :, 1], im4[:, :, 2],
                    im4[:, :, 3], fused_d]).astype(np.uint8)   # (H,W,5)

    h0, w0 = im.shape[:2]
    if rect_mode:
        if resize_short:
            r = self.imgsz / min(h0, w0)
            if r != 1:
                w, h = (math.ceil(w0 * r), self.imgsz) if h0 < w0 else (self.imgsz, math.ceil(h0 * r))
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
        else:
            r = self.imgsz / max(h0, w0)
            if r != 1:
                w, h = (min(math.ceil(w0 * r), self.imgsz), min(math.ceil(h0 * r), self.imgsz))
                im = cv2.resize(im, (w, h), interpolation=cv2.INTER_LINEAR)
    elif not (h0 == w0 == self.imgsz):
        im = cv2.resize(im, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
    if im.ndim == 2:
        im = im[..., None]

    # cache=False：不写 self.ims 缓存，每次都重读，避免 5 通道被当成 4 通道缓存
    return im, (h0, w0), im.shape[:2]


# ============================================================ 2A. 第 0 层包装
class CleanStemCacheWrapper(nn.Module):
    """第 0 层外包：0 新增参数，只缓存先验，绝不把 fused_d 送进 Stem。

    forward 返回 self.base(x[:, :4])，与 E120 的第 0 层输入逐位相同 ——
    这是 S8 相对 S7 最关键的一处改动：入口零污染。
    """

    def __init__(self, base_conv):
        super().__init__()
        self.base = base_conv
        # 供层 16/19 读取；普通属性，不进 state_dict、不重复计参数
        self._depth_prior = None

    @property
    def conv(self):
        # train_s8.py / eval_s8.py / 旧脚本靠 model[0].conv.weight 读输入通道
        return self.base.conv

    def forward(self, x):
        rgb_real = x[:, :4]          # B,G,R,real_d —— 与 E120 完全一致
        real_d = x[:, 3:4]
        fused_d = x[:, 4:5]
        hole_mask = (real_d == 0).float()
        # 三通道先验只挂在属性上，Stem 一个像素都不碰它
        self._depth_prior = torch.cat([real_d, fused_d, hole_mask], dim=1)
        return self.base(rgb_real)


# ============================================================ 2B. 层 16/19 包装
class DepthHoleCoordAttnWrapper(nn.Module):
    """零参数下采样 + 坐标注意力：把深度/洞先验变成有界倍率乘回主特征。

    参数构成（feat_ch=64 时约 2.3K，feat_ch=128 时同量级）：
        conv_shared  5→mid, 1×1 + BN + SiLU
        conv_h       mid→feat_ch, 1×1
        conv_w       mid→feat_ch, 1×1
        alpha        (1, feat_ch, 1, 1) 初值 0.1
    mid = max(16, feat_ch // reduction)，reduction 默认 8。
    """

    def __init__(self, base, stem_module, feat_ch, reduction=8):
        super().__init__()
        self.base = base
        self._stem_box = [stem_module]        # 普通 list：deepcopy 后仍指向同一个 stem
        self.feat_ch = feat_ch
        mid = max(16, feat_ch // reduction)
        self.mid = mid

        # 坐标注意力的共享压缩层：输入是 5 通道（mean/amax/real_d/fused_d/hole）
        self.conv_shared = nn.Sequential(
            nn.Conv2d(5, mid, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid),
            nn.SiLU(),
        )
        # H/W 两个方向各自回到 feat_ch
        self.conv_h = nn.Conv2d(mid, feat_ch, kernel_size=1)
        self.conv_w = nn.Conv2d(mid, feat_ch, kernel_size=1)
        # 有界门控强度：scale = 1 + 0.25·tanh(alpha)·(a_h·a_w − 0.5)·2 ∈ [0.75, 1.25]
        self.alpha = nn.Parameter(torch.full((1, feat_ch, 1, 1), 0.1))

        # 注意：这里不用 zeros_ 初始化 conv_h/conv_w。
        # 曾经写过 zeros_，单元自检④立刻抓到 conv_shared 的梯度恒为 0：
        # 反向要从 conv_h/conv_w 的权重流回共享层，权重为 0 时整条链断掉，
        # 第一个 epoch 共享层完全学不到东西（S8 自检踩过）。
        # 默认初始化下 a_h·a_w≈0.25，scale≈0.9875，起点同样温和且梯度通畅。

    def forward(self, x):
        out = self.base(x)
        prior = self._stem_box[0]._depth_prior
        if prior is None:
            # 极端情况（单独调用本层、没走完整前向）：退化成恒等，不炸
            return out
        # 零参数对齐：把 3 通道先验池化到当前特征图尺寸
        prior_ds = F.adaptive_avg_pool2d(prior, output_size=out.shape[2:])

        # 空间特征压缩：通道均值 + 通道最大 → 2 通道，与先验拼成 5 通道联合图
        u = torch.cat(
            [out.mean(dim=1, keepdim=True), out.amax(dim=1, keepdim=True), prior_ds],
            dim=1,
        )                                     # (B, 5, H, W)

        # 坐标注意力：沿 W 池化得 u_h (B,5,H,1)，沿 H 池化得 u_w (B,5,1,W)
        u_h = u.mean(dim=3, keepdim=True)
        u_w = u.mean(dim=2, keepdim=True)
        # 拼成 (B,5,H+W,1) 过共享层，再拆回两个方向
        y = torch.cat([u_h, u_w.transpose(2, 3)], dim=2)
        y = self.conv_shared(y)
        y_h, y_w = torch.split(y, [out.shape[2], out.shape[3]], dim=2)
        a_h = torch.sigmoid(self.conv_h(y_h))                 # (B,C,H,1)
        a_w = torch.sigmoid(self.conv_w(y_w.transpose(2, 3)))  # (B,C,1,W)

        scale = 1.0 + 0.25 * torch.tanh(self.alpha) * (a_h * a_w - 0.5) * 2.0
        return out * scale


# ============================================================ 2C. 挂载
def _out_channels(layer):
    """取 C3k2/C2PSA 这类层的输出通道：cv2 可能是单个 Conv，也可能是 ModuleList。"""
    tail = layer.cv2[-1] if hasattr(layer.cv2, "__getitem__") else layer.cv2
    conv2d = tail.conv if hasattr(tail, "conv") else tail
    return conv2d.weight.shape[0]


def apply_s8(model, reduction=8):
    """在已加载预训练权重的模型上挂 S8，返回说明。model 是 DetectionModel。"""
    layers = model.model
    before = sum(p.numel() for p in model.parameters())

    original0 = layers[0]
    stem = CleanStemCacheWrapper(original0)
    for attr in ("i", "f", "type", "np"):
        if hasattr(original0, attr):
            setattr(stem, attr, getattr(original0, attr))
    layers[0] = stem

    # 普通 list 引用：deepcopy 时保持与 model[0] 同一对象，且不重复计入参数
    stem_box = [stem]
    attached = []
    for idx in (16, 19):
        base = layers[idx]
        feat_ch = _out_channels(base)
        wrapped = DepthHoleCoordAttnWrapper(base, stem, feat_ch, reduction=reduction)
        for attr in ("i", "f", "type", "np"):
            if hasattr(base, attr):
                setattr(wrapped, attr, getattr(base, attr))
        layers[idx] = wrapped
        attached.append({"layer": idx, "feat_ch": feat_ch, "mid": wrapped.mid})

    after = sum(p.numel() for p in model.parameters())
    return {
        "surgery": "s8_dh_ca",
        "added_params": after - before,
        "total_params": after,
        "before_params": before,
        "attached": attached,
        "reduction": reduction,
    }


def make_trainer(reduction=8):
    """绑定到 S8 的 PoseTrainer：get_model 挂结构，build_dataset 注 5 通道加载。"""

    class S8PoseTrainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            info = apply_s8(model, reduction=reduction)
            detail = ", ".join(f"层{a['layer']} feat_ch={a['feat_ch']} mid={a['mid']}"
                               for a in info["attached"])
            print(f"[s8] DH-CA 挂载完成：新增参数 {info['added_params']:,}，"
                  f"总参数 {info['total_params']:,}（基准 {info['before_params']:,}）；{detail}",
                  flush=True)
            return model

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            ds.load_image = types.MethodType(s8_load_image, ds)
            return ds

    return S8PoseTrainer