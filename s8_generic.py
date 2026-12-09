r"""第 10 轮：把 DH-CA 装到别的骨干上（YOLOv8n-pose / YOLO11n-pose），不硬编码层号。

和 s8_dh_ca.py 的分工：
    s8_dh_ca.py   —— 模块本体（CleanStemCacheWrapper / DepthHoleCoordAttnWrapper）、
                     5 通道 Dataset 补丁、固定 16/19 的 apply_s8、模式自检。
    s8_generic.py —— 只做两件事：① 解析任意 YOLO-pose 的 P3/P4 真实层号；
                     ② 用解析出来的层号调用 s8_dh_ca 里那套一模一样的包装类。

为什么必须动态解析：v8 的 head.f 是 [15, 18, 21]，11 和 26 是 [16, 19, 22]，
层号差 1 是因为 v8 的 backbone 少一层 SPPF 前置的 C2f。硬编码 16/19 装到 v8 上
会包错层（v8 的第 16 层不是 head 的输入），所以按 `head.f` + 实测特征图尺寸定位。

术语（与 s8_dh_ca.py 一致）：
    real_d  = hand_r2 第 4 通道（原生 npy 编码，0=洞）
    fused_d = hand_r2_fuse 第 4 通道（洞里换成对齐后的生成深度）
    prior   = cat([real_d, fused_d, hole]) 3 通道先验，只在 P3/P4 用
"""

import sys
import types
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
SIBLING = REPO.parent

import s8_dh_ca  # noqa: E402  必须在 ultralytics 之前 import：它顺手打了 5 通道推理补丁
from s8_dh_ca import (  # noqa: E402
    CleanStemCacheWrapper,
    DepthHoleCoordAttnWrapper,
    VALID_MODES,
    _out_channels,
    mode_selfcheck,
    s8_load_image,
)
from ultralytics.models.yolo.pose.train import PoseTrainer  # noqa: E402

# 三代 4 通道起点权重（第 4 路 = 前三路逐位置平均，之前已逐位核过）
BACKBONE_WEIGHTS = {
    "v8": REPO / "yolo11_4ch" / "yolov8n-pose_4ch.pt",
    "v11": REPO / "yolo11_4ch" / "yolo11n-pose_4ch.pt",
    "v26": REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt",
}


def resolve_injection_points(net, imgsz=640, verbose=True):
    """解析骨干的 P3/P4：只看 Pose head 的输入层，按实测输出尺寸判 stride。

    返回 {"p3": {"layer", "ch", "size"}, "p4": {...}, "head_f": [...], "total_layers": n}
    判定规则：stride 8（imgsz/8 = 80×80）是 P3，stride 16（40×40）是 P4。
    """
    head = net.model[-1]
    head_inputs = [int(i) for i in (getattr(head, "f", None) or [])]
    if not head_inputs:
        raise RuntimeError(f"{type(head).__name__} 没有 f 字段，无法定位 head 输入层")

    shapes = {}
    hooks = []

    def make_hook(idx):
        def hook(_module, _inp, out):
            if isinstance(out, torch.Tensor):
                shapes[idx] = tuple(out.shape)

        return hook

    for i, layer in enumerate(net.model):
        hooks.append(layer.register_forward_hook(make_hook(i)))

    stem_in = net.model[0].conv.weight.shape[1] if hasattr(net.model[0], "conv") else 3
    # 探针张量必须跟模型同一个 device/dtype：模型已经 .to("cuda") 时用 CPU 零张量会报
    # "Input type (torch.FloatTensor) and weight type (torch.cuda.FloatTensor)"
    ref = next(net.parameters())
    was_training = net.training
    net.eval()
    with torch.no_grad():
        net(torch.zeros(1, stem_in, imgsz, imgsz, device=ref.device, dtype=ref.dtype))
    for h in hooks:
        h.remove()
    if was_training:
        net.train()

    found = {}
    for idx in head_inputs:
        shape = shapes.get(idx)
        if shape is None:
            continue
        c, h, w = shape[1], shape[2], shape[3]
        stride = imgsz // h
        if stride == 8:
            found["p3"] = {"layer": idx, "ch": c, "size": f"{h}x{w}", "stride": 8}
        elif stride == 16:
            found["p4"] = {"layer": idx, "ch": c, "size": f"{h}x{w}", "stride": 16}

    if "p3" not in found or "p4" not in found:
        raise RuntimeError(f"没找到 P3/P4：head.f={head_inputs}，实测尺寸 "
                           f"{ {i: shapes.get(i) for i in head_inputs} }")

    points = {
        "p3": found["p3"],
        "p4": found["p4"],
        "head_f": head_inputs,
        "total_layers": len(net.model),
        "stem_in_ch": stem_in,
    }
    if verbose:
        detail = "，".join(
            f"{k.upper()} 层 {v['layer']}（{v['ch']} 通道，{v['size']}，stride {v['stride']}）"
            for k, v in (("p3", found["p3"]), ("p4", found["p4"]))
        )
        print(f"[r10] 注入点解析：共 {len(net.model)} 层，head.f={head_inputs}；{detail}", flush=True)
    return points


def apply_s8_generic(model, reduction=8, mode="full", alpha_init=None, amp=None,
                     points=None, verbose=True):
    """把 DH-CA 装到 model（任意 YOLO-pose 的 DetectionModel）上，层号来自 points。

    和 s8_dh_ca.apply_s8 用的是同一对包装类、同一套 crypto：
        - 第 0 层 CleanStemCacheWrapper：只把 4 通道送进原 conv0，先验挂属性
        - P3/P4 各一个 DepthHoleCoordAttnWrapper
    """
    if mode not in VALID_MODES:
        raise ValueError(f"未知模式 {mode!r}，只能是 {VALID_MODES}")
    if points is None:
        points = resolve_injection_points(model, verbose=verbose)

    layers = model.model
    before = sum(p.numel() for p in model.parameters())
    inject_layers = (points["p3"]["layer"], points["p4"]["layer"])

    info = s8_dh_ca.apply_s8(model, reduction=reduction, mode=mode,
                             inject_layers=inject_layers, alpha_init=alpha_init, amp=amp)
    info["points"] = points
    info["backbone_layers"] = inject_layers

    if verbose:
        detail = "，".join(
            f"{n} 层 {a['layer']}（feat_ch={a['feat_ch']} mid={a['mid']}）"
            for n, a in zip(("P3", "P4"), info["attached"])
        )
        print(f"[r10] DH-CA 挂载完成（mode={info['mode']}，alpha_init={info['alpha_init']}，"
              f"amp={info['amp']}）：新增参数 {info['added_params']:,}，"
              f"总参数 {info['total_params']:,}（基准 {info['before_params']:,}）；{detail}", flush=True)
    if before != info["before_params"]:
        raise RuntimeError("挂载前后参数量口径不一致，说明中途被改过")
    return info


def make_generic_trainer(reduction=8, mode="full", alpha_init=None, amp=None):
    """跨骨干版的 PoseTrainer：get_model 先解析 P3/P4 再挂 DH-CA，build_dataset 注 5 通道。"""

    class GenericS8PoseTrainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            info = apply_s8_generic(model, reduction=reduction, mode=mode,
                                    alpha_init=alpha_init, amp=amp)
            mode_selfcheck(model, mode, p3_idx=info["points"]["p3"]["layer"])
            return model

        def build_dataset(self, img_path, mode="train", batch=None):
            ds = super().build_dataset(img_path, mode, batch)
            ds.load_image = types.MethodType(s8_load_image, ds)
            return ds

    return GenericS8PoseTrainer
