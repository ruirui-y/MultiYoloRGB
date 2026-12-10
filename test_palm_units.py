r"""第 12 轮开训前的强制单元测试：手心 6 关键点版的 DH-CA，全 PASS 才允许开训。

四项（对应本轮指令「二、开训前单元测试」）：
    ① 结构与算力统计：3ch / 4ch / 5ch(+DH-CA) 三态的总参数量、
       统一 640×640 FlopCounterMode GFLOPs，ΔParams 必须仍是 +6,944
    ② alpha=0 零初始化恒等性：注入前后前向输出 max_abs_diff 必须严格为 0
    ③ alpha_init=0.1 下 FP32 + FP16 含空洞 batch 前反向：无 NaN/Inf，
       DH-CA 全部参数梯度非零
    ④ 手心 5 通道在线拼图：palm_s8.palm_load_image 必须出 (H,W,5)，
       且实采深度与生成深度不是同一张图（否则等于两路重复输入）

为什么参数量要按手心配置（nc=1, kpt_shape=[6,3]）建模型：
    手心是 6 个关键点，ultralytics 的 Pose head 输出通道随 kpt_shape 变，
    拿官方 17 点权重直接数参数会把手心的数报大。这里用 PoseModel(cfg, ch=C,
    nc=1, data_kpt_shape=[6,3]) + load(起点权重) 复刻训练时的真实模型。
    DH-CA 的 +6,944 与 head 无关（只挂在第 0/16/19 层），所以 Δ 与手背一致。

跑法：./.venv/Scripts/python.exe test_palm_units.py
"""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import palm_s8  # noqa: E402,F401  （必须在 ultralytics 前 import：打 5 通道推理补丁）
import s8_generic  # noqa: E402
from s8_generic import apply_s8_generic, resolve_injection_points  # noqa: E402
from ultralytics.nn.tasks import PoseModel  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []

WEIGHTS_3CH = REPO / "weights" / "yolo26n-pose.pt"
WEIGHTS_4CH = REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt"
PALM_KPT = [6, 3]
PALM_NC = 1


def record(name: str, ok: bool, detail: str) -> None:
    RESULTS.append((name, ok, detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)


def collect_tensors(obj, out=None):
    """把模型输出里所有 Tensor 收集起来（头部在不同版本返回 tuple/list 混搭）。"""
    if out is None:
        out = []
    if isinstance(obj, torch.Tensor):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            collect_tensors(item, out)
    elif isinstance(obj, dict):
        for item in obj.values():
            collect_tensors(item, out)
    return out


def build_palm_model(channels: int, weights: Path):
    """按手心配置（nc=1, kpt_shape=[6,3]）建模型并载入起点权重，复刻训练时的真实结构。

    PoseModel.load() 要的是「模型对象 / checkpoint 字典」，不是路径字符串 ——
    训练时 ultralytics 传的也是 `self.model`（DetectionModel 实例），这里照同一条路走。
    """
    from ultralytics import YOLO

    source = YOLO(str(weights), task="pose").model        # 起点权重模型实例
    model = PoseModel("yolo26-pose.yaml", ch=channels, nc=PALM_NC,
                      data_kpt_shape=PALM_KPT, verbose=False)
    model.load(source)                                    # 骨干按形状对上，17 点 head 自动丢弃重建
    model.eval()
    return model


def flops_of(net, imgsz=640, ch=4):
    """统一 640×640 口径的 GFLOPs（FlopCounterMode，训练态，与手背 measure_params_flops 同口径）。"""
    from torch.utils.flop_counter import FlopCounterMode

    was_training = net.training
    net.train()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        net(torch.zeros(1, ch, imgsz, imgsz))
    if not was_training:
        net.eval()
    return counter.get_total_flops() / 1e9


def count_params(net) -> int:
    return sum(p.numel() for p in net.parameters())


def test_1_structure() -> dict:
    """① 三态参数量 + GFLOPs（手心 6 点配置）。"""
    m3 = build_palm_model(3, WEIGHTS_3CH)
    m4 = build_palm_model(4, WEIGHTS_4CH)
    p3, p4 = count_params(m3), count_params(m4)
    f3, f4 = flops_of(m3, ch=3), flops_of(m4, ch=4)

    m5 = build_palm_model(4, WEIGHTS_4CH)
    points = resolve_injection_points(m5, verbose=True)
    info = apply_s8_generic(m5, mode="full", alpha_init=0.1, amp=0.25, points=points, verbose=True)
    p5 = count_params(m5)
    f5 = flops_of(m5, ch=5)

    detail = (f"参数 3ch {p3:,} / 4ch {p4:,} / 5ch {p5:,}（Δ{p5 - p4:+,}，"
              f"{(p5 - p4) / p4 * 100:+.2f}%）；GFLOPs 3ch {f3:.2f} / 4ch {f4:.2f} / 5ch {f5:.2f}"
              f"（Δ{f5 - f4:+.2f}）")
    ok = (p5 - p4 == 6944 and info["added_params"] == 6944
          and [a["layer"] for a in info["attached"]] == [points["p3"]["layer"], points["p4"]["layer"]])
    record("① 结构与算力统计（3ch/4ch/5ch，手心 6 点）", ok, detail)
    return {"p3": p3, "p4": p4, "p5": p5, "f3": f3, "f4": f4, "f5": f5,
            "points": points, "added": info["added_params"]}


def make_hole_batch(batch: int = 2, ch: int = 5, size: int = 640):
    """造一个含空洞的 5 通道 batch：real_d 有 0 区（洞），gen_d 与它不同。"""
    torch.manual_seed(0)
    x = torch.zeros(batch, ch, size, size)
    x[:, :3] = torch.rand(batch, 3, size, size)
    x[:, 3] = 120.0
    x[:, 3, : size // 4, : size // 4] = 0.0        # 洞
    x[:, 4] = 200.0
    return x


def test_2_zero_identity() -> None:
    """② alpha=0 时注入前后必须逐位相同。

    注意：必须拿「同一个模型的两份拷贝」比（一份包 DH-CA、一份不包）。
    不能各建一次 PoseModel —— 手心 6 点 head 是新建的随机权重，
    两次建出来的 head 不一样，比出来的差值跟 DH-CA 无关。
    """
    import copy

    source = build_palm_model(4, WEIGHTS_4CH)
    m4 = copy.deepcopy(source).eval()
    m5 = copy.deepcopy(source)
    info = apply_s8_generic(m5, mode="full", alpha_init=0.0, amp=0.25, verbose=False)
    for layer in (m5.model[info["attached"][0]["layer"]], m5.model[info["attached"][1]["layer"]]):
        with torch.no_grad():
            layer.alpha.zero_()
    m5.eval()

    x5 = make_hole_batch(batch=1)
    with torch.no_grad():
        out4 = collect_tensors(m4(x5[:, :4]))
        out5 = collect_tensors(m5(x5))
    max_diff = max(float((a - b).abs().max()) for a, b in zip(out4, out5))
    record("② alpha=0 零初始化恒等性", max_diff == 0.0, f"注入前后输出 max_abs_diff={max_diff:.3e}")


def dhca_params(net, info) -> dict[str, torch.nn.Parameter]:
    """DH-CA 自己新增的参数（按名字过滤，两层各 4 个张量 + BN 的 weight/bias）。"""
    picked = {}
    for name, param in net.named_parameters():
        if any(k in name for k in ("conv_shared", "conv_h", "conv_w", "alpha")):
            picked[name] = param
    return picked


def test_3_fp32_fp16() -> None:
    """③ FP32 + FP16 含空洞 batch 前反向：无 NaN/Inf，DH-CA 参数梯度全非零。"""
    for dtype_name, use_half in (("FP32", False), ("FP16", True)):
        model = build_palm_model(4, WEIGHTS_4CH)
        info = apply_s8_generic(model, mode="full", alpha_init=0.1, amp=0.25, verbose=False)
        if use_half:
            model = model.half()
        model.train()

        x = make_hole_batch(batch=2)
        x = x.half() if use_half else x
        outs = collect_tensors(model(x))
        # 用 FP32 累加：FP16 下把 14 个头输出直接相加会溢出成 inf，
        # inf + (-inf) = nan，那是这个求和写法的问题，不是模型的问题。
        loss = sum(t.float().sum() for t in outs)
        loss.backward()

        grads = dhca_params(model, info)
        zero = [n for n, p in grads.items() if p.grad is None or float(p.grad.abs().sum()) == 0.0]
        bad = [n for n, p in grads.items()
               if p.grad is not None and not torch.isfinite(p.grad).all()]
        nan_out = [i for i, t in enumerate(outs) if not torch.isfinite(t).all()]
        loss_value = float(loss.detach())
        ok = not zero and not bad and not nan_out and loss_value == loss_value and abs(loss_value) != float("inf")
        record(f"③ {dtype_name} 含空洞 batch 前反向", ok,
               f"输出 {len(outs)} 个张量、loss={loss_value:.3f}、梯度为 0 的 {len(zero)} 个、"
               f"非有限梯度 {len(bad)} 个、NaN/Inf 输出 {len(nan_out)} 个、"
               f"DH-CA 参数 {len(grads)} 个全非零={not zero}")
        if zero:
            print(f"      梯度为 0 的：{zero[:4]}")


def test_4_loader() -> None:
    """④ 手心 5 通道在线拼图：形状、真实/生成两路不同、洞掩码可算。"""
    class FakeDS:
        imgsz = 640
        im_files = [str(palm_s8.REAL_IMAGES / "test" / f)
                    for f in sorted(p.name for p in (palm_s8.REAL_IMAGES / "test").glob("*.png"))[:1]]

    ds = FakeDS()
    im, ori, resized = palm_s8.palm_load_image(ds, 0, rect_mode=True)
    stem = Path(ds.im_files[0]).stem
    _, real_d, gen_d = palm_s8.palm_read_5ch(stem, "test")
    diff_px = int((real_d != gen_d).sum())
    hole_px = int((real_d == 0).sum())
    ok = (im.ndim == 3 and im.shape[2] == 5 and diff_px > 0
          and im.dtype == np.uint8 and ori == (720, 1280))
    record("④ 手心 5 通道在线拼图", ok,
           f"shape={im.shape} dtype={im.dtype} ori={ori} resized={resized}；"
           f"实采≠生成 的像素 {diff_px:,}，实采空洞 {hole_px:,}")


def main() -> None:
    print("=" * 62)
    print("手心 6 关键点版 DH-CA 开训前单元自检")
    print("=" * 62)
    stats = test_1_structure()
    test_2_zero_identity()
    test_3_fp32_fp16()
    test_4_loader()

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print("=" * 62)
    print(f"自检结果: {passed}/{len(RESULTS)} PASS")
    if passed != len(RESULTS):
        print("有未通过项，禁止开训")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
