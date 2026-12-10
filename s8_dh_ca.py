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


def set_fuse_images(path):
    """换掉第 5 路生成深度的来源目录（半监督数据集要指向 hand_r2_semi_fuse）。"""
    global FUSE_IMAGES
    FUSE_IMAGES = Path(path).resolve()
    print(f"[s8] 第 5 路生成深度改读 {FUSE_IMAGES}")
    return FUSE_IMAGES

# 四种运行模式（第 5 轮消融开关 + 第 6 轮门控幅度消融）：
#   full  —— 原逻辑，逐位不变（第 4 轮的 S8 就是这么跑的）：幅度 0.25、alpha 初值 0.1
#   id    —— 消融 A：结构与初始化全同，只把调制关掉（scale ≡ 1.0）
#   nogen —— 消融 B：调制正常，只把先验里的生成深度那一路置零
#   open  —— 消融 C：把幅度上限从 0.25 放开到 1.0，alpha 初值 0.25
#            （初始约 ±24%，最大可学到 ±100%，用来看"小幅有界"是不是限制项）
VALID_MODES = ("full", "id", "nogen", "open")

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

    def __init__(self, base_conv, mode="full"):
        super().__init__()
        self.base = base_conv
        self.s8_mode = mode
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
        # 第 4 轮训练出来的 checkpoint 用 pickle 还原，不会走 __init__，
        # 因此这里必须 getattr 兜底：老权重没有 s8_mode 属性 = full。
        if getattr(self, "s8_mode", "full") == "nogen":
            # 消融 B：结构与调制全部保留，只是让先验里的生成深度那一路全零 ——
            # 网络从此看不到 hand_r2_fuse，只剩真实深度与洞掩码。
            fused_d = torch.zeros_like(fused_d)
        # 洞掩码跟着输入 dtype 走：写死 .float() 会让 FP16 推理时先验变 float32，
        # 撞上 conv_shared 的半精度权重报 "Input type Float and weight type Half"
        hole_mask = (real_d == 0).to(real_d.dtype)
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

    def __init__(self, base, stem_module, feat_ch, reduction=8, mode="full",
                 alpha_init=None, amp=None):
        """alpha_init / amp 默认 None = 按 mode 取老口径（full 是 0.1 / 0.25）。

        第 10 轮跨骨干复用要按实验指令把 alpha 初值设成 0.0（模块起点即恒等），
        所以开两个显式开关；不传时逐位保持第 4~6 轮的行为。
        """
        super().__init__()
        self.base = base
        self._stem_box = [stem_module]        # 普通 list：deepcopy 后仍指向同一个 stem
        self.feat_ch = feat_ch
        self.s8_mode = mode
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
        # 有界门控强度：full/id/nogen 用 scale = 1 + 0.25·tanh(alpha)·(a_h·a_w − 0.5)·2 ∈ [0.75, 1.25]
        # open 消融把幅度放开到 1.0（alpha 初值 0.25）→ 初始约 ±24%，最大可学到 ±100%
        # amp / alpha_init 显式传入时以传入值为准（第 10 轮跨骨干用 alpha_init=0.0）
        self.s8_amp = (1.0 if mode == "open" else 0.25) if amp is None else float(amp)
        init_alpha = (0.25 if mode == "open" else 0.1) if alpha_init is None else float(alpha_init)
        self.alpha_init_used = init_alpha
        self.alpha = nn.Parameter(torch.full((1, feat_ch, 1, 1), init_alpha))

        # 注意：这里不用 zeros_ 初始化 conv_h/conv_w。
        # 曾经写过 zeros_，单元自检④立刻抓到 conv_shared 的梯度恒为 0：
        # 反向要从 conv_h/conv_w 的权重流回共享层，权重为 0 时整条链断掉，
        # 第一个 epoch 共享层完全学不到东西（S8 自检踩过）。
        # 默认初始化下 a_h·a_w≈0.25，scale≈0.9875，起点同样温和且梯度通畅。

    def _attention(self, out, prior):
        """算出 a_h / a_w / scale 三个张量。forward 与只读体检脚本共用这一份实现。"""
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

        # 调制幅度：full/id/nogen = 0.25（有界 ±25%）；open = 1.0（最大 ±100%）。
        # getattr 兜底：第 4/5 轮的 checkpoint 没有 s8_amp 属性，必须按 0.25 走，逐位不变。
        amp = getattr(self, "s8_amp", 0.25)
        scale = 1.0 + amp * torch.tanh(self.alpha) * (a_h * a_w - 0.5) * 2.0
        return a_h, a_w, scale

    def forward(self, x):
        out = self.base(x)
        # 老 checkpoint（第 4 轮）没有 s8_mode 属性 → 按 full 处理，逐位不变
        if getattr(self, "s8_mode", "full") == "id":
            # 消融 A：结构、初始化、数据全部与 full 逐位相同，只把调制关掉
            # （scale ≡ 1.0；注意力的那几个卷积因此拿不到梯度，权重停在初值）
            return out * 1.0
        prior = self._stem_box[0]._depth_prior
        if prior is None:
            # 极端情况（单独调用本层、没走完整前向）：退化成恒等，不炸
            return out
        _, _, scale = self._attention(out, prior)
        return out * scale


# ============================================================ 2C. 挂载
def _out_channels(layer):
    """取 C3k2/C2PSA 这类层的输出通道：cv2 可能是单个 Conv，也可能是 ModuleList。"""
    tail = layer.cv2[-1] if hasattr(layer.cv2, "__getitem__") else layer.cv2
    conv2d = tail.conv if hasattr(tail, "conv") else tail
    return conv2d.weight.shape[0]


def _in_channels(layer):
    """取一层的输入通道：优先 cv1，退化时取该层第一个 Conv2d。"""
    if hasattr(layer, "cv1") and hasattr(layer.cv1, "conv"):
        return layer.cv1.conv.weight.shape[1]
    for module in layer.modules():
        if isinstance(module, nn.Conv2d):
            return module.weight.shape[1]
    raise AttributeError(f"取不到 {type(layer).__name__} 的输入通道")


def apply_s8(model, reduction=8, mode="full", inject_layers=(16, 19), alpha_init=None, amp=None):
    """在已加载预训练权重的模型上挂 S8，返回说明。model 是 DetectionModel。

    inject_layers 默认 (16, 19) = YOLO26-pose 的 P3/P4；第 10 轮跨骨干由
    s8_generic.apply_s8_generic 动态解析后传进来，本函数本身不认识骨干型号。
    """
    if mode not in VALID_MODES:
        raise ValueError(f"未知模式 {mode!r}，只能是 {VALID_MODES}")
    layers = model.model
    before = sum(p.numel() for p in model.parameters())

    original0 = layers[0]
    stem = CleanStemCacheWrapper(original0, mode=mode)
    for attr in ("i", "f", "type", "np"):
        if hasattr(original0, attr):
            setattr(stem, attr, getattr(original0, attr))
    layers[0] = stem

    # 普通 list 引用：deepcopy 时保持与 model[0] 同一对象，且不重复计入参数
    stem_box = [stem]
    attached = []
    for idx in inject_layers:
        base = layers[idx]
        feat_ch = _out_channels(base)
        wrapped = DepthHoleCoordAttnWrapper(base, stem, feat_ch, reduction=reduction, mode=mode,
                                            alpha_init=alpha_init, amp=amp)
        # 新卷积默认建在 CPU；若调用方已经把模型搬到 GPU（单元测试/只读体检会这么干），
        # 必须跟着被包的那一层走，否则前向报
        # "Input type (torch.cuda.FloatTensor) and weight type (torch.FloatTensor)"
        ref = next(base.parameters())
        wrapped.to(device=ref.device, dtype=ref.dtype)
        for attr in ("i", "f", "type", "np"):
            if hasattr(base, attr):
                setattr(wrapped, attr, getattr(base, attr))
        layers[idx] = wrapped
        attached.append({"layer": idx, "feat_ch": feat_ch, "mid": wrapped.mid})

    after = sum(p.numel() for p in model.parameters())
    return {
        "surgery": "s8_dh_ca",
        "mode": mode,
        "added_params": after - before,
        "total_params": after,
        "before_params": before,
        "attached": attached,
        "reduction": reduction,
        "alpha_init": attached and layers[inject_layers[0]].alpha_init_used,
        "amp": attached and layers[inject_layers[0]].s8_amp,
    }


def mode_selfcheck(model, mode="full", verbose=True, p3_idx=16):
    """开跑前的 1 秒自检：用假图直接验消融开关有没有生效，不通过就抛异常。

    p3_idx 是要检查的那一层（默认 16 = YOLO26 的 P3；跨骨干时由调用方传真实层号）。

    三种模式各验一条最关键的断言（都在 CPU 上、只用两层，耗时约 1 秒）：
        full  —— 先验第 2 路必须等于输入的第 5 路（生成深度真的进来了）
        nogen —— 先验第 2 路必须恒 0，且第 1/3 路正常非零
        id    —— 层 16 的前向输出必须与它 base 的输出逐位相同（调制真的关掉了）
        open  —— 第 0 层先验正常，且初始 scale 的展开幅度明显宽于 full 的 ±2.5%
    """
    impl = model if hasattr(model, "model") else model
    layer0 = impl.model[0]
    layer16 = impl.model[p3_idx]

    fake = torch.zeros(1, 5, 64, 64)
    fake[:, 3] = 120.0          # 真实深度：非零
    fake[0, 3, :8, :8] = 0.0    # 埋 64 个洞像素
    fake[:, 4] = 200.0          # 生成深度：与真实值明显不同
    with torch.no_grad():
        layer0(fake)
    prior = layer0._depth_prior
    assert prior is not None and prior.shape[1] == 3, f"先验形状异常: {prior.shape}"

    if mode == "nogen":
        max_fused = float(prior[:, 1].abs().max())
        sum_real = float(prior[:, 0].abs().sum())
        sum_hole = float(prior[:, 2].sum())
        assert max_fused == 0.0, f"nogen 自检失败：生成深度没有置零（max={max_fused}）"
        assert sum_real > 0.0, "nogen 自检失败：真实深度全 0"
        assert 0.0 < sum_hole < prior.shape[0] * 64 * 64, f"nogen 自检失败：洞掩码异常 sum={sum_hole}"
        detail = f"生成深度 max={max_fused:.1e} 真实深度 sum={sum_real:.0f} 洞掩码 sum={sum_hole:.0f}"
    elif mode == "id":
        # id 模式要拿真实形状探一下：层 16 的输入通道数 ≠ 它的输出通道数
        in_ch = _in_channels(layer16)
        probe = torch.randn(1, in_ch, 16, 16)
        with torch.no_grad():
            modulated = layer16(probe)
            plain = layer16.base(probe)
        assert torch.equal(modulated, plain), \
            f"id 自检失败：调制没关掉 max|Δ|={float((modulated - plain).abs().max()):.3e}"
        detail = f"层16 输入 {in_ch} 通道探针：输出 == base 输出（逐位），max|Δ|=0.0e+00"
    elif mode == "open":
        # open 模式：结构参数一个不多不少，只把门控幅度与 alpha 初值放开
        in_ch = _in_channels(layer16)
        probe = torch.randn(1, in_ch, 16, 16)
        with torch.no_grad():
            out = layer16.base(probe)
            _, _, scale = layer16._attention(out, prior)
        lo = float(scale.min())
        hi = float(scale.max())
        spread = max(abs(lo - 1.0), abs(hi - 1.0))
        assert float(layer16.s8_amp) == 1.0, f"open 自检失败：幅度不是 1.0（{layer16.s8_amp}）"
        assert abs(float(layer16.alpha.detach().mean()) - 0.25) < 1e-6, \
            f"open 自检失败：alpha 初值不是 0.25（{float(layer16.alpha.detach().mean()):.4f}）"
        assert spread > 0.05, f"open 自检失败：初始 scale 只展开 ±{spread * 100:.1f}%，没放宽"
        detail = (f"层16 初始 scale ∈ [{lo:.4f}, {hi:.4f}]（±{spread * 100:.1f}%）；"
                  f"alpha 初值 0.25、幅度 1.0（full 是 ±{0.25 * math.tanh(0.1) * 100:.1f}%）")
    else:
        assert torch.equal(prior[:, 1], fake[:, 4]), "full 自检失败：先验第 2 路不是输入第 5 路"
        detail = "生成深度 == 输入第 5 路（逐位）"

    if verbose:
        print(f"[s8] 模式自检通过（mode={mode}）：{detail}", flush=True)
    return True


def make_trainer(reduction=8, mode="full", alpha_init=None, amp=None):
    """绑定到 S8 的 PoseTrainer：get_model 挂结构，build_dataset 注 5 通道加载。

    mode: full（原逻辑）/ id（关掉调制）/ nogen（先验里生成深度置零）/ open（幅度放开）。
    alpha_init / amp: 只在显式传值时覆盖，默认 None = 按 mode 的老口径。
    """

    class S8PoseTrainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            info = apply_s8(model, reduction=reduction, mode=mode,
                            alpha_init=alpha_init, amp=amp)
            detail = ", ".join(f"层{a['layer']} feat_ch={a['feat_ch']} mid={a['mid']}"
                               for a in info["attached"])
            print(f"[s8] DH-CA 挂载完成（mode={info['mode']}）：新增参数 {info['added_params']:,}，"
                  f"总参数 {info['total_params']:,}（基准 {info['before_params']:,}）；{detail}",
                  flush=True)
            # 开跑前的 1 秒自检：拿假图跑一次，确认这个模式真的生效了
            mode_selfcheck(model, mode)
            return model

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            ds.load_image = types.MethodType(s8_load_image, ds)
            return ds

    return S8PoseTrainer