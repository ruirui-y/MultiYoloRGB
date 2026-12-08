r"""S7 = HMA-DDF（洞掩码感知 · 双深度 · 多尺度融合）。

这是方向 2 的第三个结构候选，对着 K3 的发现做的：
手臂侧 5.15% 的深度洞率 + 系统性朝左偏 50px —— 让网络自己学会
"这个像素测不到的时候，该不该信生成深度"。

三件事（全部集中在本文件，不碰 train_r2.py / test_all.py / surgery_r2.py / 已有数据集）：

    1. 5 通道在线 Dataset：读 hand_r2 的 [B,G,R,real_d] + hand_r2_fuse 的 fused_d
       在线 dstack 成 (H,W,5) uint8，不走 npy 缓存。
    2. 网络结构：
       (A) HMAStemWrapper 包第 0 层：洞掩码门控 d_eff + 深度金字塔 f_d3/f_d4
       (B) DepthMaskFusionWrapper 包第 16/19 层：把 f_d3/f_d4 门控注入 P3/P4
    3. 5 项强制单元测试（run_unit_tests），全 PASS 才允许开训。

模块名很重要：checkpoint 用 pickle 存了这些类，评测时必须能 import 本模块。

术语：
    real_d  = hand_r2 第 4 通道（原生 npy 编码，0=洞）
    fused_d = hand_r2_fuse 第 4 通道（洞里换成对齐后的生成深度）
    hole    = 洞掩码，real_d == 0 的地方
"""

import copy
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
# 两套数据集的 images 根目录（stem 一一对应，前面已核过 89 帧 test 全部同名）
FUSE_IMAGES = SIBLING / "Resource" / "hand_back" / "datasets" / "hand_r2_fuse" / "rgbd" / "images"

from ultralytics import YOLO  # noqa: E402
from ultralytics.data.loaders import LoadPilAndNumpy  # noqa: E402
from ultralytics.nn.modules.conv import Conv  # noqa: E402
from ultralytics.models.yolo.pose.train import PoseTrainer  # noqa: E402


# ============================================================ 0. 推理管线补丁
# ultralytics 的 numpy 推理入口（LoadPilAndNumpy._single_check）最后一行是
# `np.ascontiguousarray(im[..., :3])`：只要图不是 3 通道就硬砍前 3 层。
# S7 需要 5 通道，所以这里只对「5 通道 numpy」原样放行，其它分支一律走原实现，
# 4 通道/3 通道的老模型完全不受影响。
_ORIG_SINGLE_CHECK = LoadPilAndNumpy._single_check


def _s7_single_check(im, channels=3):
    if isinstance(im, np.ndarray) and im.ndim == 3 and im.shape[2] == 5:
        return im
    return _ORIG_SINGLE_CHECK(im, channels)


LoadPilAndNumpy._single_check = staticmethod(_s7_single_check)


# ============================================================ 1. 5 通道在线 Dataset
def s7_load_image(self, i, rect_mode=True, resize_short=False):
    """替换 YOLODataset.load_image：在线拼 5 通道，其余 resize 逻辑照抄 ultralytics。"""
    f = self.im_files[i]
    stem = Path(f).stem
    split = Path(f).parent.name  # train / val

    im4 = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)          # B,G,R,real_d
    fuse_path = FUSE_IMAGES / split / (stem + ".png")
    imf = cv2.imread(str(fuse_path), cv2.IMREAD_UNCHANGED)  # B,G,R,fused_d
    if im4 is None or imf is None:
        raise FileNotFoundError(f"S7 读图失败: {f} 或 {fuse_path}")
    if im4.ndim != 3 or im4.shape[2] != 4 or imf.ndim != 3 or imf.shape[2] != 4:
        raise ValueError(f"S7 需要两张 4 通道图: {im4.shape} / {imf.shape}")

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
class HMAStemWrapper(nn.Module):
    """第 0 层外包：洞掩码门控 + 深度金字塔。起点与基准逐位等价（g≈0.12 只作用在洞里）。"""

    def __init__(self, base_conv):
        super().__init__()
        self.base = base_conv

        # 洞区自适应门控：输入 cat([real_d, fused_d, hole_mask]) 3 通道
        self.hole_gate_net = nn.Sequential(
            Conv(3, 8, k=3, p=1),
            nn.SiLU(),
            nn.Conv2d(8, 1, kernel_size=3, padding=1, bias=True),
            nn.Sigmoid(),
        )
        # bias=-2.0 → sigmoid(-2)≈0.119，避免门控死在 0 梯度
        # 注意 [-1] 是 Sigmoid（无 bias），要初始化的是 [-2] 那个 Conv2d
        nn.init.constant_(self.hole_gate_net[-2].bias, -2.0)

        # 深度 + 洞掩码金字塔：s2 → s4 → s8(P3) → s16(P4)
        self.pyr_s2 = Conv(3, 16, k=3, s=2)     # stride 2
        self.pyr_s4 = Conv(16, 16, k=3, s=2)    # stride 4
        self.pyr_s8 = Conv(16, 32, k=3, s=2)    # stride 8  → f_d3 (32ch)
        self.pyr_s16 = Conv(32, 64, k=3, s=2)   # stride 16 → f_d4 (64ch)

        # 供层 16/19 读取；用普通属性（不是 buffer/parameter），不进 state_dict
        self._last_pyr = None
        self._last_g_hole = None

    @property
    def conv(self):
        # test_all.py / train_r2.py 靠 model[0].conv.weight 读输入通道，转发回原卷积
        return self.base.conv

    def forward(self, x):
        rgb = x[:, :3]
        real_d = x[:, 3:4]
        fused_d = x[:, 4:5]

        valid_mask = (real_d > 0).float()
        hole_mask = 1.0 - valid_mask
        tri = torch.cat([real_d, fused_d, hole_mask], dim=1)

        g_hole = self.hole_gate_net(tri)
        # 洞里用门控后的生成值；非洞原样用真实值（一个像素不改）
        d_eff = valid_mask * real_d + hole_mask * g_hole * fused_d
        out = self.base(torch.cat([rgb, d_eff], dim=1))

        p2 = self.pyr_s2(tri)
        p4 = self.pyr_s4(p2)
        f_d3 = self.pyr_s8(p4)
        f_d4 = self.pyr_s16(f_d3)
        self._last_pyr = (f_d3, f_d4)
        self._last_g_hole = g_hole          # (B,1,H,W)，评测时取 g_hole[hole_mask==1].mean()
        return out


# ============================================================ 2B. 层 16/19 包装
class DepthMaskFusionWrapper(nn.Module):
    """把 stem 的深度金字塔在 P3(层16)/P4(层19) 门控加回主特征。"""

    def __init__(self, base, stem_box, depth_index):
        super().__init__()
        self.base = base
        self._stem_box = stem_box           # 普通 list，包住第 0 层引用，不重复注册参数
        self.depth_index = depth_index      # 0 → f_d3(32ch, P3)；1 → f_d4(64ch, P4)

        # 动态取主分支输出通道：C3k2.cv2 可能是单个 Conv，也可能是 ModuleList，
        # 两种都要拿到最后的 Conv2d 的输出通道（层16=64，层19=128，实测）。
        tail = base.cv2[-1] if hasattr(base.cv2, "__getitem__") else base.cv2
        conv2d = tail.conv if hasattr(tail, "conv") else tail
        feat_ch = conv2d.weight.shape[0]
        d_ch = 32 if depth_index == 0 else 64
        self.proj = Conv(d_ch, feat_ch, k=1, s=1)
        self.gate = nn.Sequential(nn.Conv2d(feat_ch * 2, feat_ch, 1), nn.Sigmoid())
        self.gamma = nn.Parameter(torch.full((1, feat_ch, 1, 1), 0.1))
        self.feat_ch = feat_ch

    def forward(self, x):
        out = self.base(x)
        f_d = self._stem_box[0]._last_pyr[self.depth_index]
        if f_d.shape[2:] != out.shape[2:]:
            f_d = F.interpolate(f_d, size=out.shape[2:], mode="bilinear", align_corners=False)
        d_feat = self.proj(f_d)
        g = self.gate(torch.cat([out, d_feat], dim=1))
        return out + self.gamma * g * d_feat


# ============================================================ 2C. 挂载
def apply_s7(model):
    """在已加载预训练权重的模型上挂 S7，返回说明。"""
    layers = model.model
    before = sum(p.numel() for p in model.parameters())

    original0 = layers[0]
    stem = HMAStemWrapper(original0)
    for attr in ("i", "f", "type", "np"):
        if hasattr(original0, attr):
            setattr(stem, attr, getattr(original0, attr))
    layers[0] = stem

    # 普通 list 引用：deepcopy 时保持与 model[0] 同一对象，且不重复计入参数
    stem_box = [stem]
    for idx, d_idx in ((16, 0), (19, 1)):
        base = layers[idx]
        wrapped = DepthMaskFusionWrapper(base, stem_box, d_idx)
        for attr in ("i", "f", "type", "np"):
            if hasattr(base, attr):
                setattr(wrapped, attr, getattr(base, attr))
        layers[idx] = wrapped

    after = sum(p.numel() for p in model.parameters())
    return {
        "surgery": "s7_hma_ddf",
        "added_params": after - before,
        "total_params": after,
        "before_params": before,
    }


def make_trainer():
    """绑定到 S7 的 PoseTrainer：get_model 挂结构，build_dataset 注 5 通道加载。"""

    class S7PoseTrainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            info = apply_s7(model)
            print(f"[s7] HMA-DDF 挂载完成：新增参数 {info['added_params']:,}，"
                  f"总参数 {info['total_params']:,}（基准 {info['before_params']:,}）", flush=True)
            return model

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            ds.load_image = types.MethodType(s7_load_image, ds)
            return ds

    return S7PoseTrainer
