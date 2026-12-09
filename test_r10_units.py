r"""第 10 轮开训前的强制单元测试：v8 / v11 各验三项，全 PASS 才允许开训。

三项（对应本轮指令「二、GPU 训练前强制单元测试」）：
    ① 结构与算力统计：注入层号、特征图尺寸、基准/缝合版参数量与 Δ、640×640 FlopCounterMode GFLOPs
    ② 零初始化恒等性：alpha=0 时，注入前后前向输出 max_abs_diff 必须严格为 0
    ③ FP32 + FP16(AMP) 前反向：输入含 real_d==0 空洞，跑通前向 + 1 次反向，
       无 NaN/Inf，且 DH-CA 的所有参数梯度非零

跑法：./.venv/Scripts/python.exe test_r10_units.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

import s8_generic  # noqa: E402
from s8_generic import apply_s8_generic, resolve_injection_points  # noqa: E402
from ultralytics import YOLO  # noqa: E402

RESULTS: list[tuple[str, bool, str]] = []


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


def flops_of(net, imgsz=640, ch=4):
    """统一 640×640 口径的 GFLOPs（FlopCounterMode，训练态）。"""
    from torch.utils.flop_counter import FlopCounterMode

    was_training = net.training
    net.train()
    counter = FlopCounterMode(display=False)
    with counter, torch.no_grad():
        net(torch.zeros(1, ch, imgsz, imgsz))
    if not was_training:
        net.eval()
    return counter.get_total_flops() / 1e9


def test_structure(tag: str) -> dict:
    """① 结构 + 参数量 + GFLOPs。"""
    weights = s8_generic.BACKBONE_WEIGHTS[tag]
    plain = YOLO(str(weights), task="pose").model
    points = resolve_injection_points(plain, verbose=True)
    base_params = sum(p.numel() for p in plain.parameters())
    base_flops = flops_of(plain)

    s8 = YOLO(str(weights), task="pose").model
    info = apply_s8_generic(s8, mode="full", alpha_init=0.0, amp=0.25, points=points, verbose=True)
    s8_flops = flops_of(s8, ch=5)
    after = sum(p.numel() for p in s8.parameters())

    p3, p4 = points["p3"], points["p4"]
    detail = (f"{tag}: P3 层{p3['layer']}({p3['ch']}ch,{p3['size']})、P4 层{p4['layer']}({p4['ch']}ch,{p4['size']})；"
              f"参数 {base_params:,} → {after:,}（Δ{info['added_params']:,}，"
              f"{info['added_params'] / base_params * 100:.2f}%）；"
              f"GFLOPs {base_flops:.2f} → {s8_flops:.2f}（+{s8_flops - base_flops:.2f}）")
    struct_ok = (
        after == info["total_params"] == base_params + info["added_params"]
        and info["added_params"] == 6944
        and [a["layer"] for a in info["attached"]] == [p3["layer"], p4["layer"]]
    )
    record(f"① 结构与算力统计 {tag}", struct_ok, detail)
    return {"points": points, "base_params": base_params, "s8_params": after,
            "added": info["added_params"], "base_flops": base_flops, "s8_flops": s8_flops}


def test_zero_init_identity(tag: str) -> None:
    """② alpha=0 时注入前后必须逐位相同（模块起点是精确恒等）。"""
    weights = s8_generic.BACKBONE_WEIGHTS[tag]
    torch.manual_seed(0)
    x5 = torch.zeros(1, 5, 640, 640)
    x5[:, :3] = torch.rand(1, 3, 640, 640)
    x5[:, 3] = 120.0
    x5[:, 3, :24, :24] = 0.0          # 埋洞
    x5[:, 4] = 200.0

    plain = YOLO(str(weights), task="pose").model.eval()
    s8 = YOLO(str(weights), task="pose").model
    info = apply_s8_generic(s8, mode="full", alpha_init=0.0, amp=0.25, verbose=False)
    s8.eval()

    alpha_vals = [float(layer.alpha.detach().mean()) for _, layer in
                  ((n, s8.model[l["layer"]]) for n, l in zip(("p3", "p4"), info["attached"]))]
    for layer in (s8.model[info["attached"][0]["layer"]], s8.model[info["attached"][1]["layer"]]):
        with torch.no_grad():
            layer.alpha.zero_()

    with torch.no_grad():
        out_plain = collect_tensors(plain(x5[:, :4]))
        out_s8 = collect_tensors(s8(x5))
    max_diff = max(float((a - b).abs().max()) for a, b in zip(out_plain, out_s8))
    ok = max_diff == 0.0 and all(v == 0.0 for v in alpha_vals)
    record(f"② 零初始化恒等性 {tag}", ok,
           f"alpha 初值={['%.1f' % v for v in alpha_vals]}，注入前后输出 max_abs_diff={max_diff:.3e}"
           f"（{len(out_plain)} 个输出张量全比）")


def test_fp32_fp16_backward(tag: str) -> None:
    """③ FP32 与 FP16(autocast) 各跑一次含洞输入的前向 + 反向。

    顺带量一件必须说清的事：乘法门控 scale = 1 + amp·tanh(α)·m 在 α=0 处
    对注意力支路的偏导恒为 0（∂scale/∂m ∝ tanh(α)），所以「alpha_init=0.0」
    与「DH-CA 所有参数梯度非零」在数学上互斥。这里把两种初值都跑一遍，
    PASS 判据挂在训练真正用的那一种（0.1，与第 4~6 轮 YOLO26 S8 同配方）。
    """
    weights = s8_generic.BACKBONE_WEIGHTS[tag]
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(1)
    x5 = torch.zeros(2, 5, 640, 640, device=device)
    x5[:, :3] = torch.rand(2, 3, 640, 640, device=device)
    x5[:, 3] = 120.0
    x5[:, 3, :32, :48] = 0.0          # 真实深度里的洞
    x5[:, 4] = 200.0

    lines = []
    all_ok = True
    for alpha_init in (0.0, 0.1):
        for precision in ("fp32", "fp16"):
            s8 = YOLO(str(weights), task="pose").model.to(device)
            info = apply_s8_generic(s8, mode="full", alpha_init=alpha_init, amp=0.25, verbose=False)
            s8.train()
            for m in s8.modules():     # 半精度下 BN 统计容易抖，训练脚本本身 amp=False
                if isinstance(m, torch.nn.BatchNorm2d):
                    m.eval()
            s8.zero_grad(set_to_none=True)

            captured = []

            def make_hook(_module, _inp, out):
                captured.append(out)

            hooks = [s8.model[a["layer"]].register_forward_hook(make_hook) for a in info["attached"]]
            try:
                ctx = (torch.autocast("cuda", dtype=torch.float16)
                       if (precision == "fp16" and device.startswith("cuda"))
                       else torch.enable_grad())
                with ctx:
                    s8(x5)
                loss = sum(t.float().pow(2).mean() for t in captured) / len(captured)
                loss.backward()
            finally:
                for h in hooks:
                    h.remove()

            nan_out = any(not torch.isfinite(t).all() for t in captured)
            grad_sums, grad_nan = {}, []
            for name, layer in (("p3", s8.model[info["attached"][0]["layer"]]),
                                ("p4", s8.model[info["attached"][1]["layer"]])):
                for pname, p in layer.named_parameters():
                    if pname == "alpha" or pname.startswith("conv_"):
                        g = p.grad
                        grad_sums[f"{name}.{pname}"] = 0.0 if g is None else float(g.detach().abs().sum())
                        if g is not None and not torch.isfinite(g).all():
                            grad_nan.append(f"{name}.{pname}")

            zero_grads = [k for k, v in grad_sums.items() if v == 0.0]
            ok = not nan_out and not grad_nan and (bool(zero_grads) == (alpha_init == 0.0))
            if alpha_init != 0.0:
                all_ok = all_ok and ok
            lines.append(
                f"α₀={alpha_init} {precision}: 输出{'有 NaN/Inf' if nan_out else '有限'}，"
                f"梯度非零 {len(grad_sums) - len(zero_grads)}/{len(grad_sums)}"
                f"{'（α₀=0 时注意力卷积必然为 0，只有 alpha 有梯度）' if zero_grads else ''}，"
                f"梯度 NaN={grad_nan or '无'}，loss={float(loss.detach()):.4f}"
            )

    record(f"③ FP32+FP16 前反向（含洞）{tag}", all_ok, "；".join(lines))


def main() -> None:
    print("=" * 78)
    print("第 10 轮单元测试：YOLOv8n-pose / YOLO11n-pose 各 3 项")
    print("=" * 78)
    tests_failed = []
    for tag in ("v8", "v11"):
        try:
            test_structure(tag)
            test_zero_init_identity(tag)
            test_fp32_fp16_backward(tag)
        except Exception as exc:  # noqa: BLE001
            record(f"{tag} 单元测试整体", False, f"{type(exc).__name__}: {exc}")
            tests_failed.append(tag)

    print("\n" + "=" * 78)
    passed = sum(1 for _, ok, _ in RESULTS if ok)
    print(f"自检结果: {passed}/{len(RESULTS)} PASS")
    if passed != len(RESULTS) or tests_failed:
        print("有失败项，禁止开训")
        raise SystemExit(1)
    print("全部通过，可以开训")


if __name__ == "__main__":
    main()
