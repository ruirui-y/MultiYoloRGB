r"""E120 与 S8-full 的纯前向推理延迟实测（batch=1，640×640，FP32 / FP16）。

两种口径都要给出，因为本机的"墙钟时间"测的不是模型：

  口径 A（任务书要求的口径）：每次前向都 `torch.cuda.synchronize()` 再读表，
      warmup 30 次 + 循环 200 次。它包含每一次 CUDA kernel 的提交开销。
      **本机在这条口径下是 CPU 提交瓶颈**：一帧要提交约 390 个 kernel，
      这台机器单次提交要几十微秒（VMware/WDDM 环境），所以 A 口径测出来 25~35 ms，
      同一模型两次运行之间还会差 40% —— 它衡量的是主机，不是模型。

  口径 B（纯 GPU 口径）：把一帧前向捕获成 CUDA Graph 后回放 200 次，
      用 cudaEvent 计时。捕获之后内核提交被折叠成一次图回放，
      剩下的就是 GPU 真正干活的时间（实测 E120 ~2.0 ms、S8 ~2.3 ms）。

论文里两个都写：A 说明"这台机器上端到端能不能实时"，B 说明"结构改动本身贵多少"。

用法：
    python bench_fps.py --seed 1
"""

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")

import s8_dh_ca   # noqa: F401  （pickle 需要，S8 权重里有自定义层）

REPO: Path = Path(__file__).resolve().parent
OUT_CSV: Path = REPO / "runs" / "r2_eval" / "fps_bench.csv"
TRAIN_ROOT: Path = Path("H:/YJJ/Yolo_RGBD/yolov8_rgbd_detection/runs/pose/runs/train_r2")


def build_net(weights: Path, channels: int, imgsz: int):
    """加载权重并返回裸网络（eval 模式、cuda）+ 对应通道数的固定输入。"""
    from ultralytics import YOLO
    m = YOLO(str(weights), task="pose")
    net = m.model.float().eval().cuda()
    x = torch.randn(1, channels, imgsz, imgsz, device="cuda")
    with torch.no_grad():
        net(x)   # 预热一次，确认通道数对得上
    return net, x


def bench_wall(net, x: torch.Tensor, warmup: int, iters: int,
               ramp_seconds: float = 3.0) -> np.ndarray:
    """口径 A：先空转把 GPU 频率拉起来，再逐次同步计时，返回每次的毫秒数。"""
    with torch.no_grad():
        t_ramp = time.perf_counter()
        while time.perf_counter() - t_ramp < ramp_seconds:
            for _ in range(20):
                net(x)
            torch.cuda.synchronize()
        for _ in range(warmup):
            net(x)
        torch.cuda.synchronize()
        times = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            t0 = time.perf_counter()
            net(x)
            torch.cuda.synchronize()
            times[i] = (time.perf_counter() - t0) * 1000.0
    return times


def bench_graph(net, x: torch.Tensor, warmup: int, iters: int, rounds: int = 5) -> np.ndarray:
    """口径 B：CUDA Graph 回放，返回每轮的平均单帧毫秒（纯 GPU 时间）。

    单轮 200 次回放的均值本身在两轮之间还会差 5%~10%，所以跑 rounds 轮取中位数，
    并且把轮间的 min/max 一并记下来，免得拿一次幸运值当结论。
    """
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
    for r in range(rounds):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        for _ in range(iters):
            graph.replay()
        e1.record()
        torch.cuda.synchronize()
        means[r] = e0.elapsed_time(e1) / iters
    return means


def main() -> None:
    ap = argparse.ArgumentParser(description="E120 vs S8-full 推理延迟实测")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--ramp-seconds", type=float, default=3.0,
                    help="正式计时前先空转几秒，把 GPU 频率拉满（闲时只有 210 MHz）")
    ap.add_argument("--graph-rounds", type=int, default=5,
                    help="CUDA Graph 口径跑几轮（每轮 iters 次回放），取轮间中位数")
    ap.add_argument("--weights-e120", default=None)
    ap.add_argument("--weights-s8", default=None)
    ap.add_argument("--pairs", default=None,
                    help="自定义对比组，格式 标签|权重路径|通道数，多组用逗号分隔；"
                         "不给就沿用第 7 轮的 E120 vs S8-full（YOLO26）。"
                         "分隔符用 | 不用 :，否则 Windows 的 H:\\ 会被当成字段分隔")
    ap.add_argument("--precisions", default="fp32,fp16",
                    help="只测哪些精度，逗号分隔（第 10 轮只要 fp32）")
    ap.add_argument("--out", default=str(OUT_CSV))
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("没有 CUDA，测不出有意义的 FPS")
    if args.pairs:
        specs = []
        for item in args.pairs.split(","):
            label, path, ch = item.rsplit("|", 2)
            specs.append((label, Path(path), int(ch)))
    else:
        we = Path(args.weights_e120) if args.weights_e120 else TRAIN_ROOT / f"e120_26_s{args.seed}" / "weights" / "best.pt"
        ws = Path(args.weights_s8) if args.weights_s8 else TRAIN_ROOT / f"s8_dhca_26_s{args.seed}" / "weights" / "best.pt"
        specs = [("E120 (4 通道基线)", we, 4), ("S8-full (DH-CA, 5 通道)", ws, 5)]
    for _, p, _ in specs:
        if not p.exists():
            raise FileNotFoundError(f"权重不存在: {p}")
    precisions = tuple(x.strip() for x in args.precisions.split(",") if x.strip())

    print(f"GPU = {torch.cuda.get_device_name(0)} ｜ torch {torch.__version__} ｜ "
          f"warmup {args.warmup} + iters {args.iters} ｜ batch=1 ｜ imgsz={args.imgsz}")
    rows: list[dict] = []
    for tag, weights, ch in specs:
        net, x32 = build_net(weights, ch, args.imgsz)
        for precision in precisions:
            net = net.half() if precision == "fp16" else net.float()
            x = x32.half() if precision == "fp16" else x32
            row = {"model": tag, "weights": weights.name, "precision": precision,
                   "batch": 1, "imgsz": args.imgsz, "warmup": args.warmup, "iters": args.iters,
                   "mean_ms": "", "std_ms": "", "min_ms": "", "max_ms": "", "fps": "",
                   "graph_mean_ms": "", "graph_std_ms": "", "graph_min_ms": "", "graph_max_ms": "",
                   "graph_fps": "", "delta_pct_vs_e120": "",
                   "graph_delta_pct_vs_e120": "", "note": ""}
            try:
                t = bench_wall(net, x, args.warmup, args.iters, args.ramp_seconds)
                row.update({
                    "mean_ms": round(float(t.mean()), 4), "std_ms": round(float(statistics.stdev(t)), 4),
                    "min_ms": round(float(t.min()), 4), "max_ms": round(float(t.max()), 4),
                    "fps": round(1000.0 / float(t.mean()), 2),
                })
                print(f"  {tag:26s} {precision:4s} A 逐次同步  mean {row['mean_ms']:7.3f} ms  "
                      f"std {row['std_ms']:5.3f}  min {row['min_ms']:7.3f}  max {row['max_ms']:7.3f}  "
                      f"FPS {row['fps']:7.2f}")
            except Exception as exc:
                row["note"] = f"A 口径失败: {type(exc).__name__}"
                print(f"  {tag} {precision} A 口径失败 -> {type(exc).__name__}: {exc}")
            try:
                gm = bench_graph(net, x, args.warmup, args.iters, args.graph_rounds)
                med = float(np.median(gm))
                row.update({"graph_mean_ms": round(med, 4),
                            "graph_std_ms": round(float(statistics.stdev(gm)), 4) if len(gm) > 1 else "",
                            "graph_min_ms": round(float(gm.min()), 4),
                            "graph_max_ms": round(float(gm.max()), 4),
                            "graph_fps": round(1000.0 / med, 2)})
                print(f"  {tag:26s} {precision:4s} B CUDA Graph 中位 {med:7.3f} ms "
                      f"(轮间 {gm.min():.3f}~{gm.max():.3f}, {args.graph_rounds} 轮 × {args.iters})  "
                      f"FPS {1000.0 / med:7.2f}（纯 GPU）")
            except Exception as exc:
                row["note"] = (row["note"] + f"; B 口径失败: {type(exc).__name__}").strip("; ")
                print(f"  {tag} {precision} B 口径失败 -> {type(exc).__name__}: {exc}")
            rows.append(row)

    # 相对增量：同一精度下，每组相对"基线组"（标签里含 E120 的第一组，没有就取第一组）
    base_label = next((s[0] for s in specs if "E120" in s[0]), specs[0][0])
    for precision in precisions:
        base = next((r for r in rows if r["precision"] == precision and r["model"] == base_label), None)
        if not base:
            continue
        for r in rows:
            if r["precision"] != precision or r["model"] == base_label:
                continue
            if base["mean_ms"] and r["mean_ms"]:
                r["delta_pct_vs_e120"] = round((r["mean_ms"] - base["mean_ms"]) / base["mean_ms"] * 100.0, 2)
            if base["graph_mean_ms"] and r["graph_mean_ms"]:
                r["graph_delta_pct_vs_e120"] = round(
                    (r["graph_mean_ms"] - base["graph_mean_ms"]) / base["graph_mean_ms"] * 100.0, 2)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["model", "weights", "precision", "batch", "imgsz", "warmup", "iters",
            "mean_ms", "std_ms", "min_ms", "max_ms", "fps",
            "graph_mean_ms", "graph_std_ms", "graph_min_ms", "graph_max_ms", "graph_fps",
            "delta_pct_vs_e120", "graph_delta_pct_vs_e120", "note"]
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n落盘 {out}  {out.stat().st_size} B")


if __name__ == "__main__":
    main()
