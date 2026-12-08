r"""把 E120 三个 seed 的 best.pt 逐张量平均成一个模型（model soup）。

为什么做这个
------------
E120 关掉早停、跑满 120 轮后，三个 seed 的 NME 是
0.029975 / 0.029556 / 0.029228，标准差只有 0.000374（基准的 1/16）。
三个模型都很稳、水平很接近，符合"可以平均"的前提。
拿掉深度（R3）和多加数据（P176）都没赢，权重平均是穷举的下一个便宜方向。

平均规则
--------
- 浮点张量（float16）：三个按 float32 累加后除以 3，再转回原 dtype，避免半精度误差。
- 整数张量（num_batches_tracked，int64）：三者相同，直接取第一个。
- checkpoint 其余字段（train_args / 版本 / epoch 等）沿用第一个模型，
  保证输出仍是 ultralytics 能加载的标准 checkpoint。

用法
----
    cd MultiYoloRGB
    .venv\Scripts\python.exe soup_e120.py
    然后 test_all.py --weights train_weight\yolo26n_e120_soup.pt ...
"""
from __future__ import annotations

from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent
SRC_ROOT = Path(r"H:\YJJ\Yolo_RGBD\yolov8_rgbd_detection\runs\pose\runs\train_r2")
SEEDS = ("e120_26_s0", "e120_26_s1", "e120_26_s2")
OUT = REPO / "train_weight" / "yolo26n_e120_soup.pt"


def load_state(name: str) -> tuple[dict, dict]:
    """读一个 seed 的 checkpoint，返回（完整 ckpt, 模型 state_dict）。"""
    path = SRC_ROOT / name / "weights" / "best.pt"
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    return ckpt, ckpt["model"].state_dict()


def average_states(states: list[dict]) -> dict:
    """逐张量平均：浮点求均值，整数取第一个。"""
    ref = states[0]
    out: dict = {}
    for key, first in ref.items():
        if first.is_floating_point():
            # 先转 float32 累加，避免 float16 直接相加丢精度
            acc = torch.zeros_like(first, dtype=torch.float32)
            for state in states:
                acc += state[key].to(torch.float32)
            out[key] = (acc / len(states)).to(first.dtype)
        else:
            # num_batches_tracked 这类计数张量：三者相同，取第一个
            assert all(torch.equal(state[key], first) for state in states[1:]), key
            out[key] = first.clone()
    return out


def main() -> None:
    ckpts, states = [], []
    for name in SEEDS:
        ckpt, state = load_state(name)
        ckpts.append(ckpt)
        states.append(state)
    print(f"载入 {len(states)} 个模型，每个 {len(states[0])} 个张量")

    ref_keys = set(states[0])
    assert all(set(s) == ref_keys for s in states[1:]), "键集合不一致，无法平均"
    assert all(s[k].shape == states[0][k].shape for s in states[1:] for k in ref_keys), \
        "张量形状不一致，无法平均"

    avg = average_states(states)

    # 平均结果必须落在三者之间（抽查第 0 层卷积权重）
    key = "model.0.conv.weight"
    vals = [float(s[key].float().mean()) for s in states]
    mean_val = float(avg[key].float().mean())
    print(f"抽查 {key}: 三个 seed = {[round(v, 6) for v in vals]}, 平均 = {mean_val:.6f}")
    assert min(vals) <= mean_val <= max(vals), "平均值跑出范围，异常"

    # 沿用第一个 checkpoint 的框架，只替换模型权重
    soup_ckpt = ckpts[0]
    soup_ckpt["model"].load_state_dict(avg, strict=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(soup_ckpt, OUT)
    print(f"已保存：{OUT}（{OUT.stat().st_size} 字节）")


if __name__ == "__main__":
    main()
