r"""S8 开跑前的 5 项强制单元测试。全 PASS 才允许启动训练，任意失败立刻停下。

    ① Dataset 自检：取 1 个样本，确认增强前后均为 5 通道、无报错
    ② 参数去重与算力：len(list(model.parameters())) == len(set(model.parameters()))，
       打印基准 / S8 / 新增参数量，以及 640×640 下的 GFLOPs（基准 vs S8）
    ③ EMA deepcopy 自检：ema.model[16]._stem_box[0] is ema.model[0]
       且 ema.model[0] is not model.model[0]
    ④ 前向 + 反向自检：
       a) 用 forward hook 证明送进原 conv0 的张量与 x[:, :4] 逐位相同（Stem 零污染）
       b) conv_shared / conv_h / conv_w / alpha16 / alpha19 全部有非零梯度
    ⑤ 保存 + 加载推理自检：保存临时 .pt 再加载，eval_s8.py 的 infer_np 对
       (720,1280,5) numpy 图正常推理并输出关键点

用法：python test_s8_units.py
"""

import copy
import os
import sys
from pathlib import Path

import numpy as np
import torch

_HERE: Path = Path(__file__).resolve()
_REPO: Path = _HERE.parent
_SIBLING: Path = _REPO.parent / "yolov8_rgbd_detection"
_DATA = _SIBLING.parent / "Resource" / "hand_back" / "datasets" / "hand_r2" / "rgbd" / "data_rgbd.yaml"
_START = _REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt"

_SIBLING_NORM: str = os.path.normcase(os.path.abspath(str(_SIBLING)))
sys.path[:] = [e for e in sys.path if e and os.path.normcase(os.path.abspath(e)) != _SIBLING_NORM]

sys.stdout.reconfigure(encoding="utf-8")

PASS = "PASS"
FAIL = "FAIL"
results: list[tuple[str, bool, str]] = []


def record(name: str, ok: bool, msg: str):
    results.append((name, ok, msg))
    print(f"[{PASS if ok else FAIL}] {name}: {msg}", flush=True)


def build_model():
    from ultralytics import YOLO
    import s8_dh_ca
    model = YOLO(str(_START), task="pose")
    base_params = sum(p.numel() for p in model.model.parameters())
    info = s8_dh_ca.apply_s8(model.model)
    return model, base_params, info


def count_flops(model, channels: int) -> float:
    """640×640 前向一次的 GFLOPs（FlopCounterMode，只统计卷积/矩阵乘）。"""
    from torch.utils.flop_counter import FlopCounterMode
    m = model.float().eval()
    x = torch.zeros(1, channels, 640, 640)
    with FlopCounterMode(display=False) as fc:
        with torch.no_grad():
            m(x)
    return fc.get_total_flops() / 1e9


def unit1_dataset():
    """① Dataset 自检：5 通道在线拼，无报错。"""
    from ultralytics.data.dataset import YOLODataset
    import s8_dh_ca

    ds = YOLODataset(img_path=str(_DATA.parent / "images" / "train"),
                     data={"channels": 5, "kpt_shape": [7, 3], "nc": 1,
                           "names": {0: "hand"}, "path": str(_DATA.parent)},
                     task="pose")
    ds.load_image = s8_dh_ca.s8_load_image.__get__(ds, YOLODataset)
    im, ori, resized = ds.load_image(0)
    # 第 4 路（fused_d）必须真的来自 hand_r2_fuse，不能恰好等于 real_d
    real = im[:, :, 3].astype(np.int16)
    fused = im[:, :, 4].astype(np.int16)
    n_diff = int((real != fused).sum())
    ok = (im.ndim == 3 and im.shape[2] == 5 and im.dtype == np.uint8 and n_diff > 0)
    record("① Dataset 5通道", ok,
           f"shape={im.shape} dtype={im.dtype} real_d!=fused_d 的像素={n_diff} "
           f"ori={ori} resized={resized}")
    return ok


def unit2_params():
    """② 参数去重与算力（GFLOPs）。"""
    from ultralytics import YOLO
    model, base_params, info = build_model()
    params = list(model.model.parameters())
    dedup = len(params) == len(set(params))

    # 基准模型单独加载一份来量 GFLOPs（4 通道）
    base_model = YOLO(str(_START), task="pose").model
    base_flops = count_flops(base_model, 4)
    s8_flops = count_flops(model.model, 5)

    ok = dedup and 5000 <= info["added_params"] <= 12000
    record("② 参数去重与算力", ok,
           f"list={len(params)} set={len(set(params))}；"
           f"基准 {base_params:,} → S8 {info['total_params']:,} "
           f"新增 {info['added_params']:,}（{info['added_params'] / base_params * 100:.2f}%）；"
           f"GFLOPs {base_flops:.2f} → {s8_flops:.2f}（{s8_flops / base_flops * 100 - 100:+.1f}%）")
    return ok


def unit3_ema():
    """③ EMA deepcopy 自检：stem_box 指向同一对象，且与原模型不共享。"""
    model, _, _ = build_model()
    ema = copy.deepcopy(model)
    a = ema.model.model[16]._stem_box[0] is ema.model.model[0]
    b = ema.model.model[19]._stem_box[0] is ema.model.model[0]
    c = ema.model.model[0] is not model.model.model[0]
    ok = a and b and c
    record("③ EMA deepcopy", ok,
           f"ema[16]._stem_box[0] is ema[0] = {a}; ema[19]._stem_box[0] is ema[0] = {b}; "
           f"ema[0] is not src[0] = {c}")
    return ok


def unit4_grads():
    """④ 前向+反向：Stem 零污染 + 所有新参数有非零梯度。"""
    model, _, _ = build_model()
    m = model.model
    m.train()
    x = torch.randn(2, 5, 640, 640)

    # a) 用 hook 抓住原 conv0 的实际输入，比对它是否逐位等于 x[:, :4]
    stem = m.model[0]
    captured = {}

    def hook(_module, inputs, _output):
        captured["in"] = inputs[0].detach().clone()

    handle = stem.base.conv.register_forward_hook(hook)
    out = m(x)
    handle.remove()
    conv_in = captured.get("in")
    expect = x[:, :4]
    zero_pollution = (
        conv_in is not None
        and conv_in.shape == expect.shape
        and bool(torch.equal(conv_in, expect))
    )

    def collect_tensors(obj):
        if torch.is_tensor(obj):
            return [obj]
        if isinstance(obj, dict):
            return [t for v in obj.values() for t in collect_tensors(v)]
        if isinstance(obj, (list, tuple)):
            return [t for v in obj for t in collect_tensors(v)]
        return []

    leaves = collect_tensors(out)
    if not leaves:
        raise RuntimeError(f"无法从模型输出构造损失: {type(out)}")
    loss = sum(o.pow(2).mean() for o in leaves)
    loss.backward()

    targets = {
        "stem_conv0_w": stem.base.conv.weight,
        "ca16_shared": m.model[16].conv_shared[0].weight,
        "ca16_h": m.model[16].conv_h.weight,
        "ca16_w": m.model[16].conv_w.weight,
        "alpha16": m.model[16].alpha,
        "ca19_shared": m.model[19].conv_shared[0].weight,
        "ca19_h": m.model[19].conv_h.weight,
        "ca19_w": m.model[19].conv_w.weight,
        "alpha19": m.model[19].alpha,
    }
    grads = {}
    for name, t in targets.items():
        g = t.grad
        grads[name] = None if g is None else float(g.abs().sum().item())

    nonzero = all(v is not None and v > 0 for v in grads.values())
    ok = zero_pollution and nonzero
    detail = ", ".join(f"{k}={'None' if v is None else f'{v:.3e}'}" for k, v in grads.items())
    record("④ 前向反向梯度", ok,
           f"Stem 零污染(conv0 输入 == x[:, :4] 逐位) = {zero_pollution}；{detail}")
    return ok


def unit5_save_load():
    """⑤ 保存+加载推理：临时 .pt → 加载 → 5 通道 numpy 出关键点。"""
    import s8_dh_ca  # noqa: F401  (让 pickle 找到自定义类)
    import eval_s8

    model, _, _ = build_model()
    tmp = Path(os.environ.get("TEMP", "/tmp")) / "s8_unit5_tmp.pt"
    # YOLO() 要加载完整 checkpoint（含 train_args/model 结构），不能只存 state_dict
    ckpt = torch.load(str(_START), map_location="cpu", weights_only=False)
    ckpt["model"] = model.model
    torch.save(ckpt, str(tmp))

    from ultralytics import YOLO
    loaded = YOLO(str(tmp), task="pose")

    img5 = np.zeros((720, 1280, 5), dtype=np.uint8)
    img5[:, :, :3] = 128
    img5[:, :, 3] = 150   # real_d 非 0 → 无洞
    img5[:, :, 4] = 120   # fused_d
    result = eval_s8.infer_np(loaded, img5, conf=0.05, imgsz=640)
    kp = getattr(result, "keypoints", None)
    n_kp = 0 if kp is None else int(kp.xy.shape[1])
    # 起点是官方 17 点人体权重，所以这里应为 17；训练后才是本项目的 7 点。
    ok = kp is not None and n_kp in (7, 17)
    record("⑤ 保存加载推理", ok,
           f"临时权重={tmp.name} 关键点组数={n_kp}（起点 17 点属正常，本项目训练后为 7）")
    try:
        tmp.unlink()
    except Exception:
        pass
    return ok


def main():
    print("=" * 70)
    print("S8 DH-CA 开跑前 5 项强制单元测试")
    print(f"起点权重: {_START}")
    print(f"数据配置: {_DATA}")
    print("=" * 70)
    checks = [unit1_dataset, unit2_params, unit3_ema, unit4_grads, unit5_save_load]
    all_ok = True
    for fn in checks:
        try:
            ok = fn()
        except Exception as exc:
            record(fn.__name__, False, f"{type(exc).__name__}: {exc}")
            ok = False
        all_ok = all_ok and ok
    print("=" * 70)
    if all_ok:
        print(f"[{PASS}] 5 项全部 PASS，允许启动 S8 训练")
    else:
        failed = [n for n, ok, _ in results if not ok]
        print(f"[{FAIL}] 失败 {len(failed)} 项: {failed} —— 不许开跑")
    print("=" * 70)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())