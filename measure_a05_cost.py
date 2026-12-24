"""A05 结构成本：参数量、640×640 GFLOPs、CUDA Graph 解耦延迟。

代表权重统一取既定 seed 0 的 last.pt（同结构不同 seed 不改变参数量与 FLOPs）。
A04 的 RGB 模型外部仍是 4 通道 BGRD，内部 3 通道主干；FLOPs 按真实前向计算。
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from torch.utils.flop_counter import FlopCounterMode

import a04_fusion  # noqa: F401
import a05_common as c

OUT = c.CONFIRM_ROOT / "cost.csv"


def capture_safe_split_input(x, mode):
    """CUDA Graph 捕获用的等价输入分流。

    原实现 `x[:, [2, 1, 0]]` 在 capture 阶段会触发不可捕获的索引算子；
    `torch.flip` 与 BGR->RGB 完全等价，并且可以被 CUDA Graph 捕获。
    """
    if x.ndim != 4 or x.shape[1] != 4 or not x.is_floating_point():
        raise ValueError("A04 需要归一化 BGRD 浮点张量")
    rgb = torch.flip(x[:, :3], dims=(1,))
    if mode == "early":
        return torch.cat((rgb, x[:, 3:4]), 1), None
    if mode == "rgb":
        return rgb, None
    if mode == "gray4":
        gray = 0.299 * rgb[:, :1] + 0.587 * rgb[:, 1:2] + 0.114 * rgb[:, 2:3]
        return rgb, gray
    return rgb, x[:, 3:4]


def representative_weight(group_id: str, seed: int = 0) -> Path:
    mode, net, part = c.parts(group_id)
    if seed in c.SEEDS_OLD:
        if mode == "native":
            p = c.REPO / "runs/a02_train" / f"a02_{part}_{net}_rgbd_s{seed}" / "weights" / "last.pt"
        else:
            p = c.REPO / "runs/a04" / group_id / f"s{seed}" / "train" / "weights" / "last.pt"
    else:
        p = c.weights(group_id, seed, "last")
    # A02 原生 v8 手背的旧权重未保留在 a02_train 命名下；同结构同入口的
    # A05 seed 3 last.pt 可作为参数量/FLOPs/FPS 代表权重，不影响结构口径。
    if not p.is_file() and seed in c.SEEDS_OLD:
        p = c.weights(group_id, c.SEEDS_NEW[0], "last")
    if not p.is_file():
        raise FileNotFoundError(p)
    return p


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def count_gflops(model, channels=4):
    model = model.float().eval()
    x = torch.zeros(1, channels, 640, 640)
    with torch.no_grad(), FlopCounterMode(display=False) as fc:
        model(x)
    return fc.get_total_flops() / 1e9


def graph_bench(net, x, warmup=30, iters=200, rounds=5):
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
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--warmup", type=int, default=30)
    parser.add_argument("--iters", type=int, default=200)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--precisions", default="fp32,fp16")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("需要 CUDA")
    # 只影响本次测速进程；不改 a04_fusion.py，也不改权重或历史评测。
    a04_fusion.split_input = capture_safe_split_input
    precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    # (槽位, 组 id, 说明)
    specs = []
    for part in ("hand", "abd"):
        specs.extend([
            ("v8_RGB", f"rgb_v8_{part}", "纯 RGB，三通道路径"),
            ("v8_native_RGBD", f"native_v8_{part}", "A02 原生四通道 RGBD"),
            ("v8_candidate_early", f"early_v8_{part}", "A04 early（四通道 RGBD，统一颜色顺序）"),
            ("v11_RGB", f"rgb_v11_{part}", "纯 RGB，三通道路径"),
            ("v11_native_RGBD", f"early_v11_{part}", "A04 四通道 RGBD 基准"),
            ("v11_candidate_p3", f"p3_v11_{part}", "A04 p3（RGB 主干 + 深度旁路）"),
        ])
    rows = []
    print(f"GPU={torch.cuda.get_device_name(0)} torch={torch.__version__} seed={args.seed}", flush=True)
    for slot, group_id, note in specs:
        mode, net, part = c.parts(group_id)
        weights = representative_weight(group_id, args.seed)
        model = YOLO(str(weights), task="pose").model
        if mode == "native":
            c.check_native_model(model, group_id)
        else:
            pass
        params = count_params(model)
        gflops = count_gflops(model, 4)
        net_eval = model.float().eval().cuda()
        x32 = torch.randn(1, 4, 640, 640, device="cuda")
        with torch.no_grad():
            net_eval(x32)
        for precision in precisions:
            net = net_eval.half() if precision == "fp16" else net_eval.float()
            x = x32.half() if precision == "fp16" else x32
            means = graph_bench(net, x, args.warmup, args.iters, args.rounds)
            med = float(np.median(means))
            rows.append({
                "slot": slot, "group_id": group_id, "group": c.label(group_id),
                "mode": mode, "backbone": net, "part": part, "weights": str(weights),
                "weights_md5": c.md5(weights), "precision": precision,
                "batch": 1, "imgsz": 640, "channels_external": 4,
                "params": params, "gflops": round(gflops, 4),
                "graph_ms_median": round(med, 4),
                "graph_ms_min": round(float(means.min()), 4),
                "graph_ms_max": round(float(means.max()), 4),
                "graph_fps": round(1000.0 / med, 2),
                "warmup": args.warmup, "iters": args.iters, "rounds": args.rounds,
                "note": note,
            })
            print(f"{slot:22s} {precision:4s} params={params:,} GFLOPs={gflops:.4f} "
                  f"graph={med:.4f} ms FPS={1000.0/med:.2f}", flush=True)
        del net_eval, x32, model
        torch.cuda.empty_cache()
    # 同骨干、同精度、同部位的相对变化；基准是 native_RGBD 槽位
    for row in rows:
        base = next((r for r in rows if r["backbone"] == row["backbone"] and r["part"] == row["part"]
                     and r["precision"] == row["precision"]
                     and r["slot"] == ("v8_native_RGBD" if row["backbone"] == "v8" else "v11_native_RGBD")), None)
        if base:
            row["params_delta_vs_native"] = row["params"] - base["params"]
            row["gflops_delta_pct_vs_native"] = round((row["gflops"] / base["gflops"] - 1) * 100, 3)
            row["fps_delta_pct_vs_native"] = round((row["graph_fps"] / base["graph_fps"] - 1) * 100, 2)
        else:
            row["params_delta_vs_native"] = 0
            row["gflops_delta_pct_vs_native"] = 0.0
            row["fps_delta_pct_vs_native"] = 0.0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    c.save_csv(OUT, rows)
    (OUT.parent / "cost_meta.json").write_text(json.dumps({
        "created_at": __import__("datetime").datetime.now().astimezone().isoformat(),
        "gpu": torch.cuda.get_device_name(0), "torch": str(torch.__version__),
        "warmup": args.warmup, "iters": args.iters, "rounds": args.rounds,
        "note": "CUDA Graph replay latency, batch 1, 640x640, median of rounds; representative seed 0 last.pt, fallback seed 3 last.pt where A02 file is absent",
        "graph_compat": "测速进程将 BGR->RGB 索引替换为等价的 torch.flip，保证 CUDA Graph 可捕获；不改训练与评测代码",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"写好了 {OUT} ({len(rows)} 行)", flush=True)


if __name__ == "__main__":
    main()
