r"""第 11 轮：手背几何拓扑约束 Loss（Geo-Topology Loss）—— 训练期辅助损失。

为什么写这一项：
第 6 轮 5-seed 显示 S8-full（DH-CA）把最难的 K3 从 56.21 压到 47.60 px（−15.3%），
但 K0（虎口）18.56→26.65（+43.5%）、K2 也回退。K0/K2 的像素误差里有一部分不是
"点画歪了"，而是"整只手的骨架比例走形"——指根间距、虎口开角对不上。
几何拓扑损失直接约束 8 条骨架边的**相对长度**与**方向余弦**，全程在 bbox 归一化
坐标系里算（除以 sqrt(bbox 面积)），所以与"手离镜头多远、手多大"无关。

推理期影响：0 新增参数、0 延迟开销。本模块只在训练时把一项加进总 loss。

挂载点（ultralytics 8.4.175，`utils/loss.py`）：
    PoseLoss26.loss()                     ← 组 loss 向量、乘 batch_size
      └─ v8PoseLoss.calculate_keypoints_loss()   ← 唯一同时拿得到 pred_kpt / gt_kpt /
                                                   kpt_mask / area 的地方
    所以在子类里覆写 calculate_keypoints_loss() 暂存 L_len/L_dir，再覆写 loss()
    把 λ_geo·(L_len + w_dir·L_dir) 追加成 loss 向量的最后一项。

⚠ 两个必须记住的坑：
  1. 父类 calculate_keypoints_loss() 会**就地**执行 `target_bboxes /= stride_tensor`，
     所以几何项必须在 super() 之前算完，而且自己算时要用 `target_bboxes / stride`
     的副本，不能就地改（否则父类会除两次，面积差 8~16 倍）。
  2. pred_kpt 的坐标是"特征图栅格单位"（anchor 解码后、乘 stride 之前），
     gt_kpt 也在同一坐标系（像素坐标除了 stride），所以两者相减天然同尺度；
     bbox 面积同样是栅格单位，sqrt(area) 直接当长度尺度用。
"""

import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.stdout.reconfigure(encoding="utf-8")

from ultralytics.utils.loss import E2ELoss, PoseLoss26  # noqa: E402
from ultralytics.utils.ops import xyxy2xywh  # noqa: E402

# 8 条骨架边（手背 7 点）：编号顺序 = 关键点编号，见 hand_r2/README.md
#   K0 虎口 / K1 食指指尖 / K2 食指根 / K3 手臂侧 / K4 无名指根 / K5 小指根 / K6 无名指侧
EDGES = (
    (0, 2),  # 虎口 — 食指根
    (2, 1),  # 食指根 — 食指尖
    (2, 4),  # 食指根 — 无名指根（掌背横向拱桥）
    (4, 5),  # 无名指根 — 小指根
    (5, 6),  # 小指根 — 无名指侧
    (0, 3),  # 虎口 — 手臂侧（锚定）
    (2, 3),  # 食指根 — 手臂侧（锚定）
    (3, 5),  # 手臂侧 — 小指根（对角约束）
)

EDGE_NAMES = (
    "K0-K2 虎口→食指根",
    "K2-K1 食指根→食指尖",
    "K2-K4 食指根→无名指根",
    "K4-K5 无名指根→小指根",
    "K5-K6 小指根→无名指侧",
    "K0-K3 虎口→手臂侧",
    "K2-K3 食指根→手臂侧",
    "K3-K5 手臂侧→小指根",
)


class GeoTopologyLoss(nn.Module):
    """骨架边的长度一致性 + 方向余弦一致性，纯函数、无参数、尺度无关。

    输入全部在"特征图栅格单位"：
        pred_xy (N,K,2)  预测关键点
        gt_xy   (N,K,2)  真值关键点
        kpt_mask (N,K)   可见性掩码（True=该点参与）
        scale   (N,1)    长度尺度（sqrt(bbox 面积)，栅格单位）
        stride  (N,1)    该正样本所在层的 stride（栅格→像素），只用来判"这条边够不够长"
    """

    def __init__(self, edges=EDGES, dir_weight=0.5, len_delta=1.0, min_edge_px=1.0, eps=1e-6):
        super().__init__()
        self.edges = tuple(edges)
        self.dir_weight = float(dir_weight)   # L_dir 的系数（总式里乘 0.5）
        self.len_delta = float(len_delta)     # SmoothL1 的 beta/delta
        self.min_edge_px = float(min_edge_px)  # 方向项只算 GT 边长 > 1px 的边
        self.eps = float(eps)

    def forward(self, pred_xy, gt_xy, kpt_mask, scale, stride):
        zero = pred_xy.sum() * 0.0
        if pred_xy.numel() == 0 or not bool(kpt_mask.any()):
            return zero, zero

        dev = pred_xy.device
        idx_i = torch.tensor([e[0] for e in self.edges], device=dev)
        idx_j = torch.tensor([e[1] for e in self.edges], device=dev)

        pred_v = pred_xy[:, idx_j] - pred_xy[:, idx_i]      # (N,E,2)
        gt_v = gt_xy[:, idx_j] - gt_xy[:, idx_i]            # (N,E,2)
        edge_vis = kpt_mask[:, idx_i] & kpt_mask[:, idx_j]  # (N,E) 两端都可见才算

        pred_len = pred_v.norm(dim=-1)                      # (N,E)
        gt_len = gt_v.norm(dim=-1)
        s = scale.clamp(min=self.eps)                       # (N,1)

        # ① 相对骨长一致性：都除以同一个尺度，所以手大手小、离镜头远近都不影响
        #    SmoothL1 == Huber（delta 同 beta），torch 新版已不推荐 smooth_l1_loss 的 beta 参数
        len_diff = F.huber_loss(pred_len / s, gt_len / s, delta=self.len_delta, reduction="none")
        w_len = edge_vis.to(len_diff.dtype)
        l_len = (len_diff * w_len).sum() / w_len.sum().clamp(min=1.0)

        # ② 方向余弦一致性：1 - cos(pred_v, gt_v)
        #    退化边（GT 长度不足 1 像素）方向噪声极大，直接跳过
        dir_ok = edge_vis & ((gt_len * stride) > self.min_edge_px)
        cos = F.cosine_similarity(pred_v, gt_v, dim=-1, eps=self.eps)
        dir_diff = 1.0 - cos
        w_dir = dir_ok.to(dir_diff.dtype)
        l_dir = (dir_diff * w_dir).sum() / w_dir.sum().clamp(min=1.0)

        return l_len, l_dir


class GeoPoseLoss26(PoseLoss26):
    """PoseLoss26 + 几何拓扑项；λ_geo=0 时与原版逐位等价（不追加任何项）。

    用法（推荐走 attach_geo_criterion，不要手搓）：
        criterion = GeoPoseLoss26(model, lambda_geo=0.05)
        loss_vec, loss_items = criterion(preds, batch)
        # loss_vec 比原版多一项 geo_loss，loss_items 多一个 "geo_loss" 键
        # 训练日志里会自动多出 train/geo_loss 一列
    """

    def __init__(self, model, tal_topk=10, tal_topk2=None,
                 lambda_geo=None, dir_weight=None, len_delta=None, min_edge_px=None):
        # E2ELoss 只会按 loss_fn(model, tal_topk=10) / loss_fn(model, tal_topk=7, tal_topk2=1) 调，
        # 所以参数默认从模型身上那份配置读（见 attach_geo_criterion），显式传参仍然支持（单元测试用）
        cfg = getattr(model, GEO_CFG_ATTR, {}) or {}
        if lambda_geo is None:
            lambda_geo = cfg.get("lambda_geo", 0.0)
        if dir_weight is None:
            dir_weight = cfg.get("dir_weight", 0.5)
        if len_delta is None:
            len_delta = cfg.get("len_delta", 1.0)
        if min_edge_px is None:
            min_edge_px = cfg.get("min_edge_px", 1.0)
        super().__init__(model, tal_topk, tal_topk2)
        self.lambda_geo = float(lambda_geo)
        self.geo = GeoTopologyLoss(dir_weight=dir_weight, len_delta=len_delta,
                                   min_edge_px=min_edge_px)
        self._geo_parts = None       # 本步的 (L_len, L_dir)，calculate_keypoints_loss 里填
        self.last_parts = None       # 给量级校准用的原始值（不含 λ）

    # ---- 覆写 ①：算几何项（必须在 super() 之前，父类会就地改 target_bboxes）----
    def calculate_keypoints_loss(self, masks, target_gt_idx, keypoints, batch_idx,
                                 stride_tensor, target_bboxes, pred_kpts):
        self._geo_parts = self._compute_geo(
            masks, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
        )
        return super().calculate_keypoints_loss(
            masks, target_gt_idx, keypoints, batch_idx, stride_tensor, target_bboxes, pred_kpts
        )

    def _compute_geo(self, masks, target_gt_idx, keypoints, batch_idx,
                     stride_tensor, target_bboxes, pred_kpts):
        zero = pred_kpts.sum() * 0.0
        if self.lambda_geo <= 0:
            return zero, zero
        if not bool(masks.any()):
            return zero, zero

        # 与父类同一套选点逻辑：把 GT 关键点按 (batch, 目标序号) 摊到每个正样本 anchor 上
        selected = self._select_target_keypoints(keypoints, batch_idx, target_gt_idx, masks)
        gt_kpt = selected[masks]                                          # (N,K,3)
        stride_pos = stride_tensor.view(1, -1).expand(masks.shape[0], -1)[masks]  # (N,1)

        gt_xy = gt_kpt[..., :2] / stride_pos[:, None, None]               # 像素 → 栅格单位
        if gt_kpt.shape[-1] == 3:
            kpt_mask = gt_kpt[..., 2] != 0
        else:
            kpt_mask = torch.ones_like(gt_kpt[..., 0], dtype=torch.bool)

        # 不就地改 target_bboxes：父类稍后还要拿它做同样的除法
        bboxes = target_bboxes / stride_tensor
        area = xyxy2xywh(bboxes[masks])[:, 2:].prod(1, keepdim=True)      # (N,1) 栅格面积
        scale = area.clamp(min=0).sqrt()

        pred_xy = pred_kpts[masks][..., :2]
        # 注意第 5 个参数要给 (N,1)：stride_pos 本体是 (N,)，直接传会跟边长 (N,E) 的最后一维
        # 撞上（报 "size of tensor a (8) must match the size of tensor b (40)"）
        return self.geo(pred_xy, gt_xy, kpt_mask, scale, stride_pos[:, None])

    # ---- 覆写 ②：把 λ·L_geo 追加到 loss 向量末尾，并多报一个 geo_loss 键 ----
    def loss(self, preds, batch):
        self._geo_parts = None
        self.last_parts = None
        vec, items = super().loss(preds, batch)
        if self.lambda_geo <= 0:
            return vec, items

        if self._geo_parts is None:      # 这批一个正样本都没有
            l_len = l_dir = vec.sum() * 0.0
        else:
            l_len, l_dir = self._geo_parts
        geo = l_len + self.geo.dir_weight * l_dir
        self.last_parts = {
            "len": float(l_len.detach()),
            "dir": float(l_dir.detach()),
            "geo": float(geo.detach()),
        }

        batch_size = preds["kpts"].shape[0]
        vec = torch.cat([vec, (self.lambda_geo * geo * batch_size).reshape(1)])
        items = {**items, "geo_loss": (self.lambda_geo * geo).detach()}
        return vec, items


GEO_CFG_ATTR = "_r11_geo_cfg"   # 每实例的几何配置（普通 dict，可进 pickle）
_ORIG_INIT_CRITERION = None     # 打完补丁后，原始的 PoseModel.init_criterion 存在这里


def _geo_init_criterion(self):
    """PoseModel.init_criterion 的替身：分支结构与原版逐字一致，只把 pose 判据换成带几何项的子类。

    ⚠ 必须是**模块级函数 + 打在类上**，不能把闭包挂到实例上：
    实例上的 bound method 进不了 pickle，训练收尾 strip_optimizer / validate 读 checkpoint 时
    会报 `'PoseModel' object has no attribute '_init_criterion'`（实测踩过，权重直接被跳过）。
    """
    from ultralytics.nn.tasks import Pose26
    from ultralytics.utils.loss import v8PoseLoss

    loss = GeoPoseLoss26 if isinstance(self.model[-1], Pose26) else v8PoseLoss
    return E2ELoss(self, loss) if getattr(self.model[-1], "one2one_cv2", None) is not None else loss(self)


def install_geo_hook():
    """把替身打到 PoseModel 类上（只打一次，返回原函数）。"""
    global _ORIG_INIT_CRITERION
    from ultralytics.nn.tasks import PoseModel

    if _ORIG_INIT_CRITERION is None:
        _ORIG_INIT_CRITERION = PoseModel.init_criterion
        PoseModel.init_criterion = _geo_init_criterion
        print("[r11] 已把 PoseModel.init_criterion 换成几何版（类级补丁，可进 pickle）", flush=True)
    return _ORIG_INIT_CRITERION


def attach_geo_criterion(model, lambda_geo=0.0, dir_weight=0.5, len_delta=1.0,
                         min_edge_px=1.0, verbose=True):
    """把几何拓扑项挂到 PoseModel 上（类级补丁 + 实例配置，延迟到 ultralytics 建 criterion 那一刻）。

    为什么不在这里直接 `model.criterion = GeoPoseLoss26(model, ...)`：
    criterion 的构造函数要读 model.stride（第一次前向之后才有）和 model.args，
    提前建会拿到没准备好的状态。改成换掉 init_criterion，
    ultralytics 何时建、我们就何时建，状态一定是对的。

    λ<=0 时**什么都不改**（连类补丁都不打），保证与原版逐位等价。
    返回一个 dict：键 "criterion" 在 ultralytics 建完判据后由回调填（这里拿不到就保持 None）。
    """
    holder = {"criterion": None, "lambda_geo": float(lambda_geo)}

    if lambda_geo <= 0:
        if verbose:
            print("[r11] λ_geo=0：不挂几何损失（与原版逐位等价）", flush=True)
        return holder

    model.__dict__[GEO_CFG_ATTR] = {
        "lambda_geo": float(lambda_geo),
        "dir_weight": float(dir_weight),
        "len_delta": float(len_delta),
        "min_edge_px": float(min_edge_px),
    }
    install_geo_hook()
    holder["cfg"] = dict(model.__dict__[GEO_CFG_ATTR])

    if verbose:
        head = model.model[-1]
        is_e2e = getattr(head, "one2one_cv2", None) is not None
        edges = "、".join(EDGE_NAMES)
        print(f"[r11] Geo-Topology Loss 挂载完成：λ_geo={lambda_geo}，"
              f"dir_weight={dir_weight}，len_delta={len_delta}，"
              f"min_edge_px={min_edge_px}，判据={'E2ELoss(one2many+one2one)' if is_e2e else '单分支'}；"
              f"约束 {len(EDGES)} 条边：{edges}", flush=True)
    return holder
