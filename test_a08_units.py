"""A08 单元自检：干净 4ch 输入、EMA/SimAM 数值、保存加载与参数核对。"""
from __future__ import annotations

import copy
import os
import tempfile

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import PoseModel

from a07_dd_ema import EMA
from a08_p5_attn import (
    EMA_CHANNELS,
    EMA_FACTOR,
    GROUPS,
    SIMAM_LAMBDA,
    SimAM,
    attach,
    attn_parameters,
    check_model,
)
from train_a08 import START


def build_native(net: str, part: str) -> PoseModel:
    prefix, _ = START[net]
    weight = os.path.join("yolo11_4ch", f"{prefix}-pose_4ch.pt")
    source = YOLO(weight, task="pose").model
    points = 7 if part == "hand" else 3
    model = PoseModel(source.yaml, nc=1, ch=4, data_kpt_shape=[points, 3], verbose=False)
    model.load(source, verbose=False)
    model.eval()
    return model


def flat_tensors(value):
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        out = []
        for item in value:
            out.extend(flat_tensors(item))
        return out
    if isinstance(value, dict):
        out = []
        for item in value.values():
            out.extend(flat_tensors(item))
        return out
    return []


def max_difference(a, b) -> float:
    left, right = flat_tensors(a), flat_tensors(b)
    if len(left) != len(right) or not left:
        raise AssertionError(f"输出结构不一致：{len(left)} vs {len(right)}")
    return max(float((x.float() - y.float()).abs().max()) for x, y in zip(left, right))


def check_simam(dtype: torch.dtype):
    torch.manual_seed(0)
    module = SimAM(SIMAM_LAMBDA).to(dtype)
    x = torch.randn(2, 256, 12, 21, dtype=dtype, requires_grad=True)
    out = module(x)
    if out.shape != x.shape or out.dtype != dtype or not torch.isfinite(out).all():
        raise AssertionError(f"SimAM {dtype} 前向失败 {tuple(out.shape)}")
    if sum(p.numel() for p in module.parameters()) != 0:
        raise AssertionError("SimAM 必须无可训练参数")
    loss = out.float().square().mean()
    loss.backward()
    if x.grad is None or not torch.isfinite(x.grad).all() or float(x.grad.abs().sum()) == 0.0:
        raise AssertionError(f"SimAM {dtype} 输入梯度异常")
    return f"{str(dtype).replace('torch.','')} 前向/反向 finite=True 梯度非零 参数=0 PASS"


def check_ema(dtype: torch.dtype):
    torch.manual_seed(0)
    module = EMA(EMA_CHANNELS, EMA_FACTOR).to(dtype)
    x = torch.randn(2, 256, 12, 21, dtype=dtype, requires_grad=True)
    out = module(x)
    if out.shape != x.shape or out.dtype != dtype or not torch.isfinite(out).all():
        raise AssertionError(f"EMA {dtype} 前向失败 {tuple(out.shape)}")
    loss = out.float().square().mean()
    loss.backward()
    for name, param in module.named_parameters():
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise AssertionError(f"EMA {dtype} 梯度异常：{name}")
        if float(param.grad.abs().sum()) == 0.0:
            raise AssertionError(f"EMA {dtype} 梯度全零：{name}")
    return f"{str(dtype).replace('torch.','')} 前向/反向 finite=True 梯度非零 PASS"


def check_model_behavior(net: str, part: str, mode: str):
    group = f"{mode}_{net}_{part}"
    native = build_native(net, part)
    variant = copy.deepcopy(native)
    attach(variant, group)
    check_model(variant, group)
    base = sum(p.numel() for p in native.parameters())
    added = attn_parameters(variant)
    expected_added = 10368 if mode == "ema_only" else 0
    if added != expected_added:
        raise AssertionError(f"{group} 新增参数异常：{added} != {expected_added}")
    if added / base >= 0.01:
        raise AssertionError(f"{group} 新增参数比例过大：{added}/{base}")
    if hasattr(variant, "a07_drop_p"):
        raise AssertionError(f"{group} 不应带 A07 深度 dropout")

    native.eval()
    variant.eval()
    torch.manual_seed(77)
    x = torch.randn(1, 4, 640, 640)
    captured = []

    def capture_conv0(_module, inputs, _output):
        captured.append(inputs[0].detach().clone())

    hook = variant.model[0].conv.register_forward_hook(capture_conv0)
    try:
        with torch.no_grad():
            y_native = native(x)
            y_variant = variant(x)
    finally:
        hook.remove()
    if not captured or not torch.equal(captured[0], x):
        raise AssertionError(f"{group} Conv0 输入不再是逐位相等的 4ch RGBD")
    if not all(torch.isfinite(t).all() for t in flat_tensors(y_variant)):
        raise AssertionError(f"{group} 前向出现非有限值")
    diff = max_difference(y_native, y_variant)
    if diff <= 0:
        raise AssertionError(f"{group} 注意力没有参与前向")
    print(
        f"[MODEL] {group}: base={base} added={added} pct={100*added/base:.4f}% "
        f"conv0_input_unchanged=True output_diff={diff:.3e} PASS",
        flush=True,
    )
    return variant


def check_save_load(model, group: str):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a08_model.pt")
        torch.save(model, path)
        loaded = torch.load(path, weights_only=False)
        check_model(loaded, group)
    print(f"[SAVE/LOAD] {group}: PASS", flush=True)


def main():
    print("[UNIT] A08 开始", flush=True)
    print("[EMA-FP32]", check_ema(torch.float32), flush=True)
    print("[EMA-FP16]", check_ema(torch.float16), flush=True)
    print("[SIMAM-FP32]", check_simam(torch.float32), flush=True)
    print("[SIMAM-FP16]", check_simam(torch.float16), flush=True)
    models = {}
    for net, part in (("v8", "hand"), ("v8", "abd"), ("v11", "hand"), ("v11", "abd")):
        for mode in ("ema_only", "simam_only"):
            models[(net, part, mode)] = check_model_behavior(net, part, mode)
    check_save_load(models[("v8", "hand", "ema_only")], "ema_only_v8_hand")
    check_save_load(models[("v8", "hand", "simam_only")], "simam_only_v8_hand")
    print("[UNIT] A08 全部 PASS", flush=True)


if __name__ == "__main__":
    main()
