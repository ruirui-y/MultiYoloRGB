"""统一口径重测参数量与 GFLOPs（第 6 轮文档整理专用）。

背景：本篇文档历史上混用过两种口径 —— 17 点官方起点的 10.29 GFLOPs 和
7 点训练态模型的 7.07 GFLOPs。这一遍全部按同一口径重测：
  7 关键点训练态模型 / 输入 1×C×640×640 / torch.utils.flop_counter.FlopCounterMode
同一段代码同时量 train（训练态，文档统一用这个）与 eval（推理态，仅作对照，
历史上写的 7.07 是这一列）。

不训练、不改权重，只前向一次。

用法：
    .venv\\Scripts\\python.exe measure_params_flops.py
输出：
    屏幕表格 + runs/r2_eval/model_cost.csv
"""

import csv
import sys
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
TRAIN_ROOT = Path(r"H:\YJJ\Yolo_RGBD\yolov8_rgbd_detection\runs\pose\runs\train_r2")
OUT_CSV = REPO / "runs" / "r2_eval" / "model_cost.csv"

# pickle 反序列化要靠这几个模块里的类，必须先导入
import s7_hma_ddf  # noqa: F401,E402
import s8_dh_ca  # noqa: F401,E402
import surgery_r2  # noqa: F401,E402

from ultralytics import YOLO  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402

# (组名, 训练目录名, 输入通道数, 手术说明)
VARIANTS = [
    ("D0", "base_26_s0", 4, "原生 npy，无结构手术"),
    ("E120", "e120_26_s0", 4, "同上，patience 拉到 120"),
    ("E120_C5", "e120_c5_26_s0", 4, "换 C5 融合数据，结构不变"),
    ("S5", "s5_26_s0", 4, "第 0 层前套 4 通道缩放 DepthScale"),
    ("S6", "s6_26_s0", 4, "第 0 层输出 + DepthGateConv 零门控支路"),
    ("S7", "s7_hmadf_26_s0", 5, "HMAStemWrapper + 层 16/19 DepthMaskFusionWrapper"),
    ("S8-full", "s8_dhca_26_s0", 5, "CleanStemCacheWrapper + 层 16/19 DH-CA"),
    ("S8-id", "s8_id_26_s0", 5, "同上，但 scale 恒 1（调制关掉）"),
    ("S8-nogen", "s8_nogen_26_s0", 5, "同上，但先验里生成深度置零"),
    ("S8-open", "s8_open_26_s0", 5, "同上，但幅度上限 0.25 → 1.0（alpha 初值 0.25）"),
]


def count_params(model) -> int:
    """可训练参数总数（与 ultralytics summary 的口径一致）。"""
    return sum(p.numel() for p in model.parameters())


def count_gflops(model, channels: int, train_mode: bool) -> float:
    """640×640 前向一次的总 FLOPs，单位 G。"""
    m = model.float()
    m.train(train_mode)
    x = torch.zeros(1, channels, 640, 640)
    with FlopCounterMode(display=False) as fc:
        if train_mode:
            m(x)
        else:
            with torch.no_grad():
                m(x)
    return fc.get_total_flops() / 1e9


def main() -> None:
    rows = []
    base_params = None
    base_train = None
    for name, run_dir, channels, note in VARIANTS:
        weights = TRAIN_ROOT / run_dir / "weights" / "best.pt"
        if not weights.exists():
            print(f"[跳过] {name}：找不到 {weights}")
            continue
        model = YOLO(str(weights), task="pose").model
        params = count_params(model)
        train_g = count_gflops(model, channels, True)
        eval_g = count_gflops(model, channels, False)
        if name == "D0":
            base_params, base_train = params, train_g
        rows.append({
            "group": name,
            "run_dir": run_dir,
            "channels": channels,
            "params": params,
            "params_delta": params - base_params if base_params else 0,
            "gflops_train": round(train_g, 2),
            "gflops_eval": round(eval_g, 2),
            "gflops_delta_pct": round((train_g / base_train - 1) * 100, 1) if base_train else 0.0,
            "note": note,
        })
        print(f"{name:<9} 参数={params:,} (+{rows[-1]['params_delta']:,})  "
              f"GFLOPs train={train_g:.2f} eval={eval_g:.2f}  ({note})")

    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUT_CSV.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n写好了：{OUT_CSV}（{len(rows)} 行）")


if __name__ == "__main__":
    main()
