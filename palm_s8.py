r"""第 12 轮：把手心（palm）跨人数据集接进 DH-CA（S8）流水线。

为什么单独一个模块：
    s8_dh_ca.py / s8_generic.py 里那套 5 通道 Dataset 是把 hand_r2 的路径写死的
    （`FUSE_IMAGES` 指向 hand_r2_fuse）。手心要用同一套网络结构、不同的两份 4 通道图，
    所以这里只重写"读哪两张图"这一步，网络结构与训练口径完全复用原实现。

手心的数据集（第一轮就建好了，本轮不重建，已逐张核过同名对齐）：
    palm_dataset/rgbd/images       4 通道（B,G,R,real_d），洞 15.68%（test）/ 17.07%（train）
    palm_dataset_gen/rgbd/images   4 通道（B,G,R,gen_d，yolo26n-depth 生成），洞 0%、饱和 1.05%
    palm_dataset_zero/rgbd/images  4 通道，第 4 路全 0（"通道空转"对照）
    palm_dataset/rgb/images        3 通道 jpg（RGB 基线，81/20/100）
    palm_dataset/rgbd/labels       6 关键点标签，606 个点全部 visibility>0

与手背的唯一差别：手心是 **6 个关键点**（手背 7 个），所以评测表只到 k5，
骨架与几何损失都不适用，本轮不碰骨架。

术语（与 s8_dh_ca.py 一致）：
    real_d  = 实采深度通道（0 = 洞）
    gen_d   = 生成深度通道（手心这份没有洞）
    prior   = cat([real_d, gen_d, hole_mask])，只在 P3/P4 用
"""

import math
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
SIBLING = REPO.parent

PALM_DATASETS = SIBLING / "Resource" / "hand_palm" / "datasets"
REAL_IMAGES = PALM_DATASETS / "palm_dataset" / "rgbd" / "images"      # 4 通道：B,G,R,real_d
GEN_IMAGES = PALM_DATASETS / "palm_dataset_gen" / "rgbd" / "images"   # 4 通道：B,G,R,gen_d
ZERO_IMAGES = PALM_DATASETS / "palm_dataset_zero" / "rgbd" / "images"  # 4 通道：第 4 路全 0

# 必须先 import s8_dh_ca：它顺手打了「5 通道 numpy 推理放行」补丁，且 checkpoint 反序列化
# 需要能 import 到 CleanStemCacheWrapper / DepthHoleCoordAttnWrapper 这两个类。
import s8_dh_ca  # noqa: E402
import s8_generic  # noqa: E402
from s8_dh_ca import mode_selfcheck  # noqa: E402
from ultralytics.models.yolo.pose.train import PoseTrainer  # noqa: E402


def palm_load_image(self, i, rect_mode=True, resize_short=False):
    """替换 YOLODataset.load_image：在线拼 5 通道（B,G,R,real_d,gen_d）。

    其余 resize 逻辑与 ultralytics 原版、以及手背的 s8_load_image 逐行相同，
    保证手心 / 手背两套数据的预处理口径一致。
    """
    f = self.im_files[i]
    stem = Path(f).stem
    split = Path(f).parent.name  # train / val

    im4 = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)                     # B,G,R,real_d
    gen_path = GEN_IMAGES / split / f"{stem}.png"
    img = cv2.imread(str(gen_path), cv2.IMREAD_UNCHANGED)              # B,G,R,gen_d
    if im4 is None or img is None:
        raise FileNotFoundError(f"手心 S8 读图失败: {f} 或 {gen_path}")
    if im4.ndim != 3 or im4.shape[2] != 4 or img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"手心 S8 需要两张 4 通道图: {im4.shape} / {img.shape}")

    gen_d = img[:, :, 3]
    im = np.dstack([im4[:, :, 0], im4[:, :, 1], im4[:, :, 2],
                    im4[:, :, 3], gen_d]).astype(np.uint8)             # (H,W,5)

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

    # cache=False：不写 self.ims 缓存，避免 5 通道被当成 4 通道缓存
    return im, (h0, w0), im.shape[:2]


def make_palm_trainer(reduction=8, mode="full", alpha_init=0.1, amp=0.25):
    """手心版 PoseTrainer：动态定位 P3/P4 挂 DH-CA，并把 5 通道在线拼图注入 Dataset。

    mode="full"  —— 先验 = [real_d, gen_d, hole]
    mode="nogen" —— 先验 = [real_d, 0, hole]（结构与参数完全相同，只少一路生成深度）
    """

    class PalmS8PoseTrainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            info = s8_generic.apply_s8_generic(
                model, reduction=reduction, mode=mode, alpha_init=alpha_init, amp=amp
            )
            mode_selfcheck(model, mode, p3_idx=info["points"]["p3"]["layer"])
            return model

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            ds.load_image = types.MethodType(palm_load_image, ds)
            return ds

        def final_eval(self):
            """收尾只做权重瘦身，不做自动验证。

            为什么跳过：5 通道（DH-CA）模型走 ultralytics 原版 validator 时，validator 会
            自己建 4 通道 dataloader，必崩 `weight of size [16, 5, 1, 1], expected
            input[1, 4, 160, 1]`（第 4 轮已知根因）。权重在训练过程中已经存好，
            评测统一走 eval_s8.py --real-images/--gen-images（手心口径），与手背同口径。
            """
            from ultralytics.utils.torch_utils import strip_optimizer

            if self.last.exists():
                strip_optimizer(self.last)
            if self.best.exists():
                strip_optimizer(self.best)
            print("[r12] 收尾跳过 ultralytics 自动验证（5 通道走原版 validator 必崩），"
                  "best.pt / last.pt 已瘦身，评测走 eval_s8.py", flush=True)

    return PalmS8PoseTrainer


def palm_read_5ch(stem: str, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """评测用读图：返回 (5 通道图, real_d, gen_d)。与训练端 palm_load_image 同源。"""
    p_real = REAL_IMAGES / split / f"{stem}.png"
    p_gen = GEN_IMAGES / split / f"{stem}.png"
    im4 = cv2.imread(str(p_real), cv2.IMREAD_UNCHANGED)
    img = cv2.imread(str(p_gen), cv2.IMREAD_UNCHANGED)
    if im4 is None or img is None:
        raise FileNotFoundError(f"手心评测读图失败: {p_real} / {p_gen}")
    if im4.ndim != 3 or im4.shape[2] != 4 or img.ndim != 3 or img.shape[2] != 4:
        raise ValueError(f"手心评测需要两张 4 通道图: {im4.shape} / {img.shape}")
    real_d = im4[:, :, 3]
    gen_d = img[:, :, 3]
    img5 = np.dstack([im4[:, :, 0], im4[:, :, 1], im4[:, :, 2], real_d, gen_d]).astype(np.uint8)
    return img5, real_d, gen_d
