"""A11 算力与速度账本：六种结构在同机、640×640、batch=1 下测参数量、GFLOPs、CUDA Graph FPS。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.flop_counter import FlopCounterMode
from ultralytics import YOLO

import a03_fusion  # noqa: F401  权重反序列化需要
import a04_fusion  # noqa: F401
import a06_rggate  # noqa: F401
import a11_rg_ablate  # noqa: F401

REPO = Path(__file__).resolve().parent
ROOT = REPO / "runs" / "a11_ch1_freeze"
OUT = ROOT / "cost.csv"


SPECS = (
    (
        "v8_RGB", "rgb_v8_abd", "runs/a04/rgb_v8_abd/s0/train/weights/last.pt",
        "v8, abdomen, pure RGB",
    ),
    (
        "v8_RGBD", "native_v8_abd", "runs/a02_train/a02_abd_v8_rgbd_s0/weights/last.pt",
        "v8, abdomen, native 4ch RGBD",
    ),
    (
        "v8_RG_Gate", "rggate_v8_abd", "runs/a06_rggate/rggate_v8_abd/s0/train/weights/last.pt",
        "v8, abdomen, RG-Gate",
    ),
    (
        "v11_RGB", "rgb_v11_hand", "runs/a04/rgb_v11_hand/s0/train/weights/last.pt",
        "v11, hand, pure RGB",
    ),
    (
        "v11_RGBD", "early_v11_hand", "runs/a04/early_v11_hand/s0/train/weights/last.pt",
        "v11, hand, early RGBD",
    ),
    (
        "v11_A03_all", "all_v11_hand", "runs/a03/all_v11_hand/s0/train/weights/last.pt",
        "v11, hand, A03 all",
    ),
)


def capture_safe_split_input(x, mode):
    """CUDA Graph 捕获时用等价 flip 代替不可捕获的 BGR 索引。"""
    if x.ndim != 4 or x.shape[1] != 4 or not x.is_floating_point():
        raise ValueError("A04 需要归一化 BGRD 浮点张量")
    rgb = torch.flip(x[:, :3], dims=(1,))
    if mode == "early":
        return torch.cat((rgb, x[:, 3:4]), 1), None
    if mode == "rgb":
        return rgb, None
    return rgb, x[:, 3:4]


def capture_safe_rg_predict_once(self, x, profile=False, embed=None):
    """RG-Gate 前向的测速副本：把 BGR 索引换成等价 flip，仅在本进程生效。"""
    if profile or embed:
        raise NotImplementedError("A06 RG-Gate 只支持标准训练与推理")
    if x.ndim != 4 or x.shape[1] != 4 or not x.is_floating_point():
        raise ValueError("A06 需要归一化 BGRD 浮点张量")
    depth = x[:, 3:4]
    x = torch.flip(x[:, :3], dims=(1,))
    saved = []
    head = self.model[-1]
    for layer in self.model:
        if layer.f != -1:
            if isinstance(layer.f, int):
                x = saved[layer.f]
            else:
                x = [x if j == -1 else saved[j] for j in layer.f]
        if layer is head:
            features = list(x)
            features[-1] = self.rg_gate(features[-1], depth)
            return head(features)
        x = layer(x)
        saved.append(x if layer.i in self.save else None)
    raise RuntimeError("未找到 Pose 头")


_SOBEL_CACHE = {}
_ORIG_SOBEL_AXES = a06_rggate._sobel_axes


def capture_safe_sobel_axes(device, dtype):
    """CUDA Graph 捕获前缓存 Sobel 常量，避免捕获中做 H2D 拷贝。"""
    key = (str(device), dtype)
    if key not in _SOBEL_CACHE:
        _SOBEL_CACHE[key] = _ORIG_SOBEL_AXES(device, dtype)
    return _SOBEL_CACHE[key]


def params_of(model) -> int:
    return sum(p.numel() for p in model.parameters())


def gflops_of(model):
    model = model.float().eval()
    x = torch.zeros(1, 4, 640, 640)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9


def graph_bench(net, x, warmup, iters, rounds):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side), torch.no_grad():
        for _ in range(10):
            net(x)
    torch.cuda.current_stream().wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(graph):
        net(x)
    for _ in range(warmup):
        graph.replay()
    torch.cuda.synchronize()
    means = np.empty(rounds, dtype=np.float64)
    for i in range(rounds):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iters):
            graph.replay()
        end.record()
        torch.cuda.synchronize()
        means[i] = start.elapsed_time(end) / iters
    return means


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    # 只影响本测速进程，不改训练/评测代码和权重。
    a04_fusion.split_input = capture_safe_split_input
    a06_rggate.RGGatePoseModel._predict_once = capture_safe_rg_predict_once
    a06_rggate._sobel_axes = capture_safe_sobel_axes
    rows = []
    for slot, group_id, rel, note in SPECS:
        weights = REPO / rel
        if not weights.is_file():
            raise FileNotFoundError(weights)
        model = YOLO(str(weights), task="pose").model
        params = params_of(model)
        gflops = gflops_of(model)
        net = model.float().eval().cuda()
        x = torch.randn(1, 4, 640, 640, device="cuda")
        with torch.no_grad():
            net(x)
        means = graph_bench(net, x, args.warmup, args.iters, args.rounds)
        med = float(np.median(means))
        rows.append({
            "slot": slot, "group_id": group_id, "weights": rel,
            "weights_md5": __import__("hashlib").md5(weights.read_bytes()).hexdigest(),
            "precision": "fp32", "batch": 1, "imgsz": 640,
            "params": params, "gflops": round(gflops, 4),
            "graph_ms_median": round(med, 4),
            "graph_ms_min": round(float(means.min()), 4),
            "graph_ms_max": round(float(means.max()), 4),
            "graph_fps": round(1000.0 / med, 2),
            "warmup": args.warmup, "iters": args.iters, "rounds": args.rounds,
            "note": note,
        })
        print(f"{slot:14s} params={params:,} GFLOPs={gflops:.4f} "
              f"graph={med:.4f} ms FPS={1000.0/med:.2f}", flush=True)
        del net, x, model
        torch.cuda.empty_cache()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "created_at": datetime.now().astimezone().isoformat(),
        "gpu": torch.cuda.get_device_name(0),
        "torch": str(torch.__version__),
        "imgsz": 640, "batch": 1, "precision": "fp32",
        "warmup": args.warmup, "iters": args.iters, "rounds": args.rounds,
        "note": "CUDA Graph replay latency; representative seed 0 last.pt; "
                "A04 BGR->RGB index replaced by equivalent torch.flip only in this benchmark process",
    }
    (out.parent / "cost_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"wrote {out} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
