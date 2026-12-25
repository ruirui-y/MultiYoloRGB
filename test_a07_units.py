"""A07 单元自检：深度 dropout、EMA 数值、原生 4ch 权重加载与保存。"""
from __future__ import annotations

import copy
import os
import tempfile

import torch
from ultralytics import YOLO
from ultralytics.nn.tasks import PoseModel

from a07_dd_ema import (
    DROP_P,
    EMA,
    GROUPS,
    attach,
    check_model,
    ema_parameters,
    apply_depth_dropout,
)
from train_a07 import START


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


def check_ema(dtype: torch.dtype):
    torch.manual_seed(0)
    module = EMA(256, 8).to(dtype)
    x = torch.randn(2, 256, 12, 21, dtype=dtype, requires_grad=True)
    out = module(x)
    if out.shape != x.shape or not torch.isfinite(out).all():
        raise AssertionError(f"EMA {dtype} 前向失败 {tuple(out.shape)}")
    loss = out.float().square().mean()
    loss.backward()
    for name, param in module.named_parameters():
        if param.grad is None or not torch.isfinite(param.grad).all():
            raise AssertionError(f"EMA {dtype} 梯度异常：{name}")
        if float(param.grad.abs().sum()) == 0.0:
            raise AssertionError(f"EMA {dtype} 梯度全零：{name}")
    finite = all(torch.isfinite(p).all() for p in module.parameters())
    return f"{str(dtype).replace('torch.','')} 前向/反向 finite={finite} 梯度非零 PASS"


def check_dropout():
    torch.manual_seed(1234)
    x = torch.ones(400, 4, 2, 2)
    y = apply_depth_dropout(x, DROP_P, True)
    if not torch.equal(y[:, :3], x[:, :3]):
        raise AssertionError("Depth-Dropout 改到了 RGB")
    dropped = int((y[:, 3] == 0).all(dim=(1, 2)).sum())
    expected = 400 * DROP_P
    if abs(dropped - expected) > 50:
        raise AssertionError(f"Depth-Dropout 比例异常：{dropped}/400")
    if not torch.equal(apply_depth_dropout(x, DROP_P, False), x):
        raise AssertionError("eval 模式不应改深度")
    if not torch.equal(apply_depth_dropout(x, 0.0, True), x):
        raise AssertionError("p=0 不应改深度")
    if not (apply_depth_dropout(x, 1.0, True)[:, 3] == 0).all():
        raise AssertionError("p=1 应整张清零")
    return f"p=0.25 实测 {dropped}/400 (期望 {expected})；eval/p=0/p=1 PASS"


def check_model_behavior(net: str, part: str):
    native = build_native(net, part)
    variant = copy.deepcopy(native)
    group = f"dd25_ema_{net}_{part}" if (net, part) in (("v8", "hand"), ("v11", "abd")) else f"dd25_{net}_{part}"
    attach(variant, group)
    check_model(variant, group)
    base = sum(p.numel() for p in native.parameters())
    added = ema_parameters(variant)
    if group.startswith("dd25_ema_"):
        if added != 10368 or added / base >= 0.01:
            raise AssertionError(f"EMA 参数异常：added={added} base={base}")
    elif added != 0:
        raise AssertionError(f"dd25 不应有 EMA 参数：{added}")

    plain = copy.deepcopy(native)
    plain_group = f"dd25_{net}_{part}"
    attach(plain, plain_group)
    check_model(plain, plain_group)
    native.eval()
    variant.eval()
    plain.eval()
    torch.manual_seed(77)
    x = torch.randn(1, 4, 640, 640)
    with torch.no_grad():
        y_native = native(x)
        y_plain = plain(x)
        y_variant = variant(x)
    if not all(torch.isfinite(t).all() for t in flat_tensors(y_variant)):
        raise AssertionError(f"{group} 前向出现非有限值")
    dd25_diff = max_difference(y_native, y_plain)
    if dd25_diff > 1e-5:
        raise AssertionError(f"eval 模式 dd25 改动了输出：{dd25_diff}")
    if group.startswith("dd25_ema_"):
        ema_diff = max_difference(y_native, y_variant)
        if ema_diff <= 0:
            raise AssertionError("EMA 没有参与前向")
        print(
            f"[MODEL] {group}: base={base} added={added} "
            f"pct={100 * added / base:.4f}% dd25_eval_diff={dd25_diff:.3e} "
            f"ema_eval_diff={ema_diff:.3e} PASS",
            flush=True,
        )
    else:
        print(
            f"[MODEL] {group}: base={base} added={added} "
            f"dd25_eval_diff={dd25_diff:.3e} PASS",
            flush=True,
        )
    return variant


def check_save_load(model, group: str):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "a07_model.pt")
        torch.save(model, path)
        loaded = torch.load(path, weights_only=False)
        check_model(loaded, group)
    print(f"[SAVE/LOAD] {group}: PASS", flush=True)


def main():
    print("[UNIT] A07 开始", flush=True)
    print("[EMA-FP32]", check_ema(torch.float32), flush=True)
    print("[EMA-FP16]", check_ema(torch.float16), flush=True)
    print("[DROPOUT]", check_dropout(), flush=True)
    models = {}
    for net, part in (("v8", "hand"), ("v8", "abd"), ("v11", "hand"), ("v11", "abd")):
        models[(net, part)] = check_model_behavior(net, part)
    check_save_load(models[("v8", "hand")], "dd25_ema_v8_hand")
    print("[UNIT] A07 全部 PASS", flush=True)


if __name__ == "__main__":
    main()
