"""A06 RG-Gate GPU 准入：梯度连通 + 非空转 + 参数量检查（不训练权重）。"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from a06_rggate import GROUPS, RGGate, check_model
from collect_a021 import DATA, REPO
from test_all import read_image
from train_a06 import ROOT, build, md5


def assert_grads(module, label):
    for name, param in module.named_parameters():
        if param.grad is None:
            raise AssertionError(f"{label}: {name} 没有梯度")
        grad = param.grad.detach()
        if not torch.isfinite(grad).all() or grad.abs().sum().item() == 0:
            raise AssertionError(f"{label}: {name} 梯度非有限或全零")


def test_geometry():
    """几何图不应改变尺寸，空洞区/整张置零不能产生 NaN。"""
    from a06_rggate import depth_geometry

    for h, w in ((640, 640), (384, 640)):
        d = torch.rand(2, 1, h, w, device="cuda", dtype=torch.float32) * 0.5 + 0.1
        d[:, :, : h // 8, : w // 8] = 0
        geo = depth_geometry(d, (h // 32, w // 32))
        assert geo.shape == (2, 3, h // 32, w // 32), geo.shape
        assert torch.isfinite(geo).all()
        d0 = torch.zeros_like(d)
        geo0 = depth_geometry(d0, (h // 32, w // 32))
        assert torch.isfinite(geo0).all() and geo0.abs().max().item() == 0
    print("PASS 几何图尺寸/空洞/全零", flush=True)


def test_module_gradients():
    """FP32/FP16 × 640×640/384×640：RG-Gate 所有参数梯度非零。"""
    for dtype_name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
        for h, w in ((640, 640), (384, 640)):
            torch.manual_seed(42)
            gate = RGGate(256).cuda().to(dtype=dtype)
            p5 = torch.randn(2, 256, h // 32, w // 32, device="cuda", dtype=dtype)
            depth = (torch.rand(2, 1, h, w, device="cuda", dtype=dtype) * 0.5 + 0.1)
            depth[:, :, : h // 8, : w // 8] = 0
            out = gate(p5, depth)
            assert out.shape == p5.shape and torch.isfinite(out).all(), (out.shape, out.dtype)
            loss = out.float().square().mean()
            assert torch.isfinite(loss)
            loss.backward()
            assert_grads(gate, f"{dtype_name}/{h}x{w}")
            print(f"PASS 梯度 {dtype_name} {h}x{w} 参数={sum(p.numel() for p in gate.parameters())}",
                  flush=True)


def tensor_from_image(path, size=(640, 640)):
    image = read_image(path, 4)
    if image.shape[1] != size[1] or image.shape[0] != size[0]:
        image = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
    if image.shape[2] != 4:
        raise AssertionError(f"需要 4 通道：{path}")
    return torch.from_numpy(image.copy()).permute(2, 0, 1)[None].to(device="cuda", dtype=torch.float32) / 255.0


def full_model_for(net, part, points):
    prefix = {"v8": "yolov8n", "v11": "yolo11n"}[net]
    source = YOLO(str(REPO / "weights" / f"{prefix}-pose.pt"), task="pose").model
    model = build(source.yaml, source, points, net).cuda().eval()
    check_model(model, f"rggate_{net}_{part}")
    return model


def test_non_idle():
    results = {}
    for net in ("v8", "v11"):
        for part, points in (("hand", 7), ("abd", 3)):
            root = DATA[part][0] / "rgbd" / "images" / "test"
            path = sorted(root.glob("*.png"))[0]
            image = tensor_from_image(path)
            if image[0, 3].gt(0).float().mean().item() <= 0:
                raise AssertionError(f"测试图片没有有效深度：{path}")
            model = full_model_for(net, part, points)
            p5_records = []
            handle = model.rg_gate.register_forward_hook(
                lambda module, inputs, output: p5_records.append(output.detach())
            )
            try:
                with torch.no_grad():
                    normal_out = model(image)
                    normal_p5 = p5_records[-1]
                    normal_pred = normal_out[0] if isinstance(normal_out, tuple) else normal_out
                    zero_image = image.clone()
                    zero_image[:, 3] = 0
                    zero_out = model(zero_image)
                    zero_p5 = p5_records[-1]
                    zero_pred = zero_out[0] if isinstance(zero_out, tuple) else zero_out
            finally:
                handle.remove()
            p5_diff = (normal_p5 - zero_p5).abs().max().item()
            pred_diff = (normal_pred - zero_pred).abs().max().item()
            gate_mean = model.rg_gate.last_gate.mean().item()
            if not (p5_diff > 0 and pred_diff > 0):
                raise AssertionError(f"A06 空转：{net}/{part} p5={p5_diff} pred={pred_diff}")
            if not (torch.isfinite(normal_p5).all() and torch.isfinite(zero_p5).all()
                    and torch.isfinite(normal_pred).all() and torch.isfinite(zero_pred).all()):
                raise AssertionError(f"A06 输出非有限：{net}/{part}")
            total = sum(p.numel() for p in model.parameters())
            added = sum(p.numel() for p in model.rg_gate.parameters())
            results[f"{net}_{part}"] = {
                "path": str(path), "point_count": points, "added_params": added,
                "total_params": total, "added_pct": 100.0 * added / total,
                "p5_max_abs_diff": p5_diff, "pred_max_abs_diff": pred_diff,
                "gate_mean_last": gate_mean,
            }
            print(
                f"PASS 非空转 {net}/{part} 新增参数={added} ({100.0 * added / total:.3f}%) "
                f"P5_diff={p5_diff:.6g} Pred_diff={pred_diff:.6g} gate_mean={gate_mean:.6f}",
                flush=True,
            )
    return results


def main():
    torch.cuda.set_device(0)
    torch.manual_seed(7)
    assert torch.cuda.is_available()
    test_geometry()
    test_module_gradients()
    results = test_non_idle()
    out = {
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "added_params_formula": 26657,
        "non_idle": results,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "unit_tests.json").write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print("A06 单元测试全部 PASS", flush=True)


if __name__ == "__main__":
    main()
