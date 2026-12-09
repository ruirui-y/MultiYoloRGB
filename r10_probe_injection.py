"""解析 v8 / 11 / 26 三代骨干的 P3、P4 注入点（禁止硬编码层号）。

做法：读 4 通道起点权重 → 用 640×640 全零输入跑一次前向，在每一层挂 forward hook 记输出形状，
从 Pose head 的 `f` 字段拿到真正的 head 输入层（neck 输出），再按 stride 判定哪个是 P3（80×80）、
哪个是 P4（40×40），顺带记录通道数。结果写 runs/r2_eval/r10_injection_points.csv。

跑法：./.venv/Scripts/python.exe r10_probe_injection.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
SIBLING = REPO.parent
OUT = REPO / "runs" / "r2_eval" / "r10_injection_points.csv"

# 三代 4 通道起点权重（都是之前转换好的，第 4 路 = 前三路逐位置平均）
WEIGHTS = {
    "v8": REPO / "yolo11_4ch" / "yolov8n-pose_4ch.pt",
    "v11": REPO / "yolo11_4ch" / "yolo11n-pose_4ch.pt",
    "v26": REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt",
}


def probe(tag: str, weight: Path) -> dict:
    """跑一次前向，返回这一代骨干的 head 输入层与 P3/P4 定位结果。"""
    import torch
    from ultralytics import YOLO

    model = YOLO(str(weight), task="pose")
    net = model.model
    head = net.model[-1]
    head_inputs = list(getattr(head, "f", []) or [])
    print(f"\n=== {tag} === 权重 {weight.name}")
    print(f"  总层数 {len(net.model)}，head 类型 {type(head).__name__}，head.f = {head_inputs}")

    shapes: dict[int, tuple] = {}
    hooks = []

    def make_hook(idx: int):
        def hook(_module, _inp, out):
            if isinstance(out, torch.Tensor):
                shapes[idx] = tuple(out.shape)

        return hook

    for i, layer in enumerate(net.model):
        hooks.append(layer.register_forward_hook(make_hook(i)))

    was_training = net.training
    net.eval()
    with torch.no_grad():
        net(torch.zeros(1, 4, 640, 640))
    for h in hooks:
        h.remove()
    if was_training:
        net.train()

    # 只在 head 的输入层里找 P3 / P4：stride 8 → 80×80，stride 16 → 40×40
    found = {}
    for idx in head_inputs:
        shape = shapes.get(idx)
        if shape is None:
            continue
        c, h, w = shape[1], shape[2], shape[3]
        stride = 640 // h
        print(f"  层 {idx:>3}  {type(net.model[idx]).__name__:<10} 输出 {c}×{h}×{w}  stride {stride}")
        if stride == 8:
            found["p3"] = (idx, c, h, w)
        elif stride == 16:
            found["p4"] = (idx, c, h, w)

    assert "p3" in found and "p4" in found, f"{tag} 没找到 P3/P4：{[shapes.get(i) for i in head_inputs]}"
    stem = net.model[0]
    stem_ch = stem.conv.weight.shape[1] if hasattr(stem, "conv") else None

    return {
        "backbone": tag,
        "weights": weight.name,
        "total_layers": len(net.model),
        "head_f": " ".join(str(i) for i in head_inputs),
        "p3_layer": found["p3"][0],
        "p3_ch": found["p3"][1],
        "p3_size": f"{found['p3'][2]}x{found['p3'][3]}",
        "p4_layer": found["p4"][0],
        "p4_ch": found["p4"][1],
        "p4_size": f"{found['p4'][2]}x{found['p4'][3]}",
        "stem_in_ch": stem_ch,
        "params": sum(p.numel() for p in net.parameters()),
    }


def main() -> None:
    rows = [probe(tag, path) for tag, path in WEIGHTS.items()]

    print("\n=== 汇总 ===")
    header = ("骨干", "P3 层", "P3 通道", "P4 层", "P4 通道", "stem 输入通道", "参数量")
    print("  " + "  ".join(f"{h:<10}" for h in header))
    for r in rows:
        print("  " + "  ".join(f"{str(v):<10}" for v in (
            r["backbone"], r["p3_layer"], r["p3_ch"], r["p4_layer"], r["p4_ch"],
            r["stem_in_ch"], r["params"],
        )))

    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n结果文件: {OUT}")


if __name__ == "__main__":
    main()
