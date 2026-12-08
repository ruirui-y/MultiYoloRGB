# HANDOFF_CONTEXT — YOLO26 手部关键点项目交接

> 生成时间：2026-12-08。所有数字直接来自本地文件 / CSV，查不到的写"未找到"。
> 本轮严格只读：未启动训练、未画 drawio。
> 唯一写入：本文件 + 4 个只读探针脚本（`_probe_handoff*.py` / `_probe_ledger.py` / `_probe_bestepoch_all.py`），可随时删除。

---

## 1. 运行环境与算力

| 项 | 值 | 来源 |
|---|---|---|
| 操作系统 | Windows 10.0.26100.1（MSYS_NT-10.0-26100，x86_64） | `cmd //c ver` / `uname -a` |
| GPU | NVIDIA GeForce RTX 4080 SUPER | `nvidia-smi` |
| 显存 | 16376 MiB 总，探测时 1717 MiB 已用 / 14331 MiB 空闲，利用率 21% | `nvidia-smi --query-gpu` |
| Python | 3.13.5 | `.venv\Scripts\python.exe -c` |
| PyTorch | 2.10.0+cu130，cuda 可用 | 同上 |
| Ultralytics | 8.4.175 | 同上 |
| 解释器路径 | `H:\YJJ\Yolo_RGBD\MultiYoloRGB\.venv\Scripts\python.exe` | 实测 |

**训练耗时（实测，来自日志 `X epochs completed in Y hours`）**：

| 场景 | 轮数 | 墙钟时间 | 折算 |
|---|---|---|---|
| 120 轮 patience=20 早停（base_26_s0） | 57 轮 | 0.219 h ≈ 13.1 min | 120 轮若跑满 ≈ 27.6 min |
| 120 轮 patience=120 跑满（e120_26_s0/s1/s2） | 120 轮 | 0.484/0.485/0.486 h ≈ 29.0/29.1/29.2 min | 约 **29 分钟 / 次** |
| v8 早停（base_v8_s0） | 66 轮 | 0.173 h ≈ 10.4 min | — |

**并行能力**：单卡 16 GB。三路并行实测显存 7390 MiB、利用率 11~37%，每轮从独占约 11 秒降到 37 秒（等效 12.3 秒/轮，快 2.4 倍）。历史最多同时跑过 3 路（run_r2.py `--jobs 3`，ThreadPoolExecutor），6 路曾因两个父进程重复启动导致目录冲突（ultralytics 自动建 `xxx-2`），**从未验证过 6 路稳定**。安全建议：**最多 3 路并行**。

---

## 2. 项目目录结构（只列核心，忽略图片和 .pt 明细）

```
H:\YJJ\Yolo_RGBD\
├── MultiYoloRGB\                    git 仓库(master)，Python 侧全部工作
│   ├── AGENTS.md(注:在 H:\YJJ\Yolo_RGBD\AGENTS.md) 项目约定
│   ├── train_r2.py                  训练脚本（核心）
│   ├── test_all.py                  统一评测脚本（核心）
│   ├── eval_done.py → scripts/eval_done.py  台账汇总
│   ├── surgery_r2.py                结构手术 S5/S6
│   ├── build_hand_r2.py             数据集构建（含 4ch 编码/fuse）
│   ├── run_r2.py                    批量训练+评测调度
│   ├── soup_e120.py                 权重平均实验（已证伪）
│   ├── cross_eval_r2.py             交叉评测（训练/测试分离）
│   ├── summarize_r2.py              3-seed 汇总
│   ├── verify_doc_numbers.py        文档数字核对
│   ├── paths.py                     全局路径常量
│   ├── docs\
│   │   ├── 00-约定与基准线.md
│   │   ├── 01-数据集篇-第4通道怎么造.md
│   │   ├── 02-模型缝合篇.md
│   │   ├── README.md
│   │   ├── drawio\  01-数据集.drawio / 02-模型缝合.drawio / 03-讲明白-seed与起点权重.drawio
│   │   ├── figures-r2\  6 张图（ch4-five / ch4-hist / split-samples / base-three / candidates / cross-eval）
│   │   └── 归档-第一轮\  7 篇 md + figures\（只读）
│   ├── runs\
│   │   ├── train_r2\               训练日志 *.log（产物在 sibling 仓库）
│   │   └── r2_eval\                ★评测 CSV 主目录
│   │       ├── all_runs.csv        42 条全量台账（每实验一行）
│   │       ├── summary_by_condition.csv  3-seed 按条件汇总
│   │       ├── runs_{base,dataset,fusion,surgery,probe}.csv  分阶段台账
│   │       └── <实验名>\summary.csv / per_image.csv / run_config.json
│   ├── train_weight\               训练权重（含 yolo26n_e120_soup.pt）
│   ├── weights\                    官方原始 3ch 权重
│   ├── yolo11_4ch\ yolo26_4ch\     4ch 改造起点权重
│   └── .venv\                      虚拟环境
├── yolov8_rgbd_detection\           采集端（非 git）
│   ├── YJJ_Pose_Scripts\
│   │   ├── 01_data\prepare_pose_rgbd_dataset.py   原始 4ch 数据准备
│   │   ├── 03_train\train_rgbd_pose.py            原训练脚本（被 train_r2.py 取代）
│   │   ├── 04_eval\eval_rgb_vs_rgbd_nme.py        ★NME/推理核心（2051 行）
│   │   └── 07_depth_clean\filter_depth.py         深度滤波
│   ├── weights\4ch\yolov8n-pose_4ch.pt            v8 起点
│   └── runs\pose\runs\train_r2\<实验名>\          ★训练实际产物（args.yaml / results.csv / weights）
└── Resource\hand_back\
    ├── raw\session1_200146 … session12_202512    原始图+npy+标签
    └── datasets\
        ├── hand_r2\                 ★基准（原生 npy，洞不补）
        ├── hand_r2_filtered / _median / _inpaint / _d1 / _gen / _fuse / _p176
        └── hand / hand_raw / hand_common …        第一轮（只读）
```

**关键 yaml** `Resource\hand_back\datasets\hand_r2\rgbd\data_rgbd.yaml`（全文）：
```yaml
path: H:/YJJ/Yolo_RGBD/Resource/hand_back/datasets/hand_r2/rgbd
train: images/train
val: images/val
test: images/test

nc: 1
names: {0: hand}
rgbd: true
channels: 4
kpt_shape: [7, 3]
```

---

## 3. 核心代码全文

### 3.1 `MultiYoloRGB/train_r2.py`（112 行，全文）

```python
r"""第二轮手背 4 通道训练脚本。

跟 `yolov8_rgbd_detection/YJJ_Pose_Scripts/03_train/train_rgbd_pose.py` 的训练超参
逐项一致，只多三件事：能指定随机种子、能指定用哪张卡、能指定输出根目录。
原来的脚本这三样都没有，而第二轮要求每个实验跑 3 个种子并且并行，所以单独复制一份。

用法：
    python train_r2.py --data <yaml> --weights <pt> --name <实验名> --seed 0
"""

import argparse
import os
import sys

import torch
from ultralytics import YOLO

sys.stdout.reconfigure(encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="第二轮手背 4 通道训练")
    p.add_argument("--data", required=True, help="数据配置 yaml 的绝对路径")
    p.add_argument("--weights", required=True, help="4 通道起始权重 .pt")
    p.add_argument("--name", required=True, help="训练输出目录名（runs/train 下）")
    p.add_argument("--seed", type=int, default=0, help="随机种子，同一配置要跑 0/1/2")
    p.add_argument("--epochs", type=int, default=120, help="总轮数")
    p.add_argument("--patience", type=int, default=20, help="早停耐心轮数")
    p.add_argument("--batch", type=int, default=4, help="批大小")
    p.add_argument("--imgsz", type=int, default=640, help="输入尺寸")
    p.add_argument("--device", default="0", help="用哪张卡，并行时给 0/1/2/3")
    p.add_argument("--channels", type=int, default=4, help="输入通道数，5 通道实验要传 5")
    p.add_argument("--project", default="runs/train_r2", help="输出根目录")
    p.add_argument("--surgery", default="none", choices=("none", "s5", "s6"), help="模型结构手术，见 surgery_r2.py")
    return p.parse_args()


def main():
    args = parse_args()

    print("=" * 62)
    print(f"实验名 {args.name}   种子 {args.seed}   卡 {args.device}")
    print(f"数据   {args.data}")
    print(f"起点   {args.weights}")
    print("=" * 62)

    # 这台机器只有一张卡；并行靠多个进程共享同一张卡，不靠 slot 分流
    use_device = "cpu" if args.device == "cpu" else str(args.device)

    model = YOLO(args.weights, task="pose")

    # 第一层的输入通道数决定这份权重能不能吃当前数据集，先验再训
    first_conv = model.model.model[0].conv
    actual = first_conv.weight.shape[1]
    print(f"第一层卷积输入通道: {actual}")
    assert actual == args.channels, f"模型是 {actual} 通道，但这次要 {args.channels} 通道"

    # 结构手术：必须在 Model.train() 重建网络之后、建优化器之前插进去，
    # 所以交给自定义 Trainer 的 get_model()，不能在这里改 model.model
    trainer = None
    if args.surgery != "none":
        import surgery_r2

        trainer = surgery_r2.make_trainer(args.surgery)
        print(f"结构手术: {args.surgery}")

    model.train(
        trainer=trainer,
        task="pose",
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=use_device,
        name=args.name,
        project=args.project,
        exist_ok=False,
        seed=args.seed,
        deterministic=True,
        patience=args.patience,
        save=True,
        plots=True,
        verbose=True,
        workers=0,
        cache=False,
        amp=False,
        # 拼图/混合会破坏关键点拓扑与深度通道，保持关闭
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        # 关键点左右有语义，翻转会把标签翻错
        fliplr=0.0,
        flipud=0.0,
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        shear=0.0,
        perspective=0.0,
        # 色彩增强会把深度通道当成颜色一起变色，必须关
        hsv_h=0.0,
        hsv_s=0.0,
        hsv_v=0.0,
        lr0=0.0005,
        lrf=0.01,
        warmup_epochs=10,
    )

    print(f"\n训练完成，结果目录: {model.trainer.save_dir}")


if __name__ == "__main__":
    main()
```

### 3.2 `MultiYoloRGB/test_all.py`（386 行，全文）

```python
"""统一测试：把所有训练权重放在同一个公共测试集上评估。

为什么独立于 GUI
----------------
GUI 适合"划分数据集"（选目录、点按钮），但批量跑多个权重做对比很笨重。
本脚本只做一件事：**给定一组权重 + 一个测试集 → 出统一口径的对比表**。

口径（与 eval_rgb_vs_rgbd_nme.py 同源，不重写算法）
--------------------------------------------------
    matched : bbox IoU >= 0.50（取 IoU 最大的预测实例）
    NME     : 每个 visibility>0 的关键点 → |pred-gt| / GT框对角线，再取平均
    分母    : 测试集全部图片（公共集全量口径）
    conf=0.05   imgsz=640
    （0.001 为历史值：会让输出框数异常的模型吐出大量 conf<0.005 的噪音框，
      而"取 IoU 最大"会被这些框带偏 → 见 runs/conf_sweep 的扫描结果）

跨模态
------
3 通道权重读 <root>/rgb/images/<split>，4 通道权重读 <root>/rgbd/images/<split>；
两模态按 **stem** 对齐（同一批帧，扩展名不同：rgb 多为 .jpg，rgbd 为 .png）。

用法
----
    cd /d H:\\YJJ\\Yolo_RGBD\\MultiYoloRGB
    .venv\\Scripts\\python.exe test_all.py

    # 换权重目录 / 测试集
    .venv\\Scripts\\python.exe test_all.py --weights-dir train_weight ^
        --dataset-root H:\\...\\dataset\\hand_common

输出
----
    runs\\test_all\\per_image.csv      每张图 × 每个模型
    runs\\test_all\\summary.csv        对比表
    runs\\test_all\\run_config.json    本次参数（可复现）
"""
from __future__ import annotations
import paths


import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_HERE: Path = Path(__file__).resolve()
_REPO: Path = _HERE.parent                                   # MultiYoloRGB
_SIBLING: Path = _REPO.parent / "yolov8_rgbd_detection"      # 同级仓库（第一阶段）
_EVAL_SCRIPT: Path = (
    _SIBLING / "YJJ_Pose_Scripts" / "04_eval" / "eval_rgb_vs_rgbd_nme.py"
)
_DEFAULT_DATASET: Path = Path(
    paths.DEFAULT_DATASET
)

# ============================================================
# 先剥离"项目根"再 import ultralytics。
# 坑：第一阶段仓库根目录下有一份 vendored ultralytics 8.3.176，
# 一旦它进入 sys.path（例如在项目根 cwd 下运行，或 GUI 的
# ProcessRunner 把项目根前置到 PYTHONPATH），import ultralytics 就会
# 命中它，导致 YOLO26 权重无法加载。本脚本必须用 8.4.x。
# ============================================================
_SIBLING_NORM: str = os.path.normcase(os.path.abspath(str(_SIBLING)))
sys.path[:] = [
    entry for entry in sys.path
    if entry and os.path.normcase(os.path.abspath(entry)) != _SIBLING_NORM
]

import ultralytics  # noqa: E402

_LOCKED_VERSION: str = ultralytics.__version__

if not _EVAL_SCRIPT.is_file():
    raise FileNotFoundError(f"第一阶段评估脚本不存在: {_EVAL_SCRIPT}")

sys.path.insert(0, str(_EVAL_SCRIPT.parent))
import eval_rgb_vs_rgbd_nme as ev  # noqa: E402

if ultralytics.__version__ != _LOCKED_VERSION:
    raise RuntimeError(
        f"ultralytics 被换掉了: {_LOCKED_VERSION} -> {ultralytics.__version__}"
    )

# 第一阶段脚本会 sys.path.insert(0, 项目根)，这里再清一次
while _SIBLING_NORM in [os.path.normcase(os.path.abspath(p)) for p in sys.path if p]:
    for index, entry in enumerate(sys.path):
        if entry and os.path.normcase(os.path.abspath(entry)) == _SIBLING_NORM:
            del sys.path[index]
            break

from ultralytics import YOLO  # noqa: E402


IMAGE_EXTS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
)
KEYPOINT_COUNT: int = 7


# ============================================================
# 参数
# ============================================================
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="统一测试：所有训练权重在同一公共测试集上评估")
    p.add_argument("--dataset-root", default=str(_DEFAULT_DATASET),
                   help=f"测试集根目录（含 rgb/ 或 rgbd/），默认 {_DEFAULT_DATASET}")
    p.add_argument("--weights-dir", default=str(_REPO / "train_weight"),
                   help="权重目录（自动收集其中所有 .pt），默认 train_weight")
    p.add_argument("--weights", nargs="+", default=None,
                   help="显式指定权重（覆盖 --weights-dir）")
    p.add_argument("--split", default="test", choices=["test"],
                   help="评估哪个 split，目前仅 test")
    p.add_argument("--match-iou", type=float, default=0.50, help="命中判定 IoU，默认 0.50")
    p.add_argument("--conf", type=float, default=0.05,
                   help="推理置信度，默认 0.05（0.001 会引入大量噪音框，"
                        "使『取 IoU 最大』挑错框，见 runs/conf_sweep）")
    p.add_argument("--imgsz", type=int, default=640, help="推理尺寸，默认 640")
    p.add_argument("--output-dir", default=str(_REPO / "runs" / "test_all"),
                   help="结果输出目录，默认 runs/test_all")
    return p.parse_args()


# ============================================================
# 工具
# ============================================================
def stem_map(directory: Path) -> dict[str, Path]:
    """图片 stem -> 路径。"""
    if not directory.is_dir():
        return {}
    return {
        p.stem: p
        for p in sorted(directory.iterdir())
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    }


def read_image(path: Path, channels: int) -> np.ndarray:
    """3 通道用 IMREAD_COLOR；4 通道必须 IMREAD_UNCHANGED，否则 Depth 被静默丢弃。"""
    flag = cv2.IMREAD_UNCHANGED if channels == 4 else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        raise FileNotFoundError(f"图像读取失败: {path}")
    if image.ndim != 3:
        raise ValueError(f"图像维度异常: {path} shape={image.shape}")
    return image


def load_model(weights: Path) -> tuple[YOLO, int, str]:
    """返回 (model, 第一层输入通道数, head 类名)。"""
    model = YOLO(str(weights))
    channels = int(model.model.model[0].conv.weight.shape[1])
    head = type(model.model.model[-1]).__name__
    return model, channels, head


def mean_of(values: list[Any]) -> float | None:
    clean = [float(v) for v in values if v is not None]
    return float(np.mean(clean)) if clean else None


# ============================================================
# 主流程
# ============================================================
def main() -> None:
    args = parse_args()
    root = Path(args.dataset_root).expanduser()
    weights_dir = Path(args.weights_dir).expanduser()
    out_dir = Path(args.output_dir).expanduser()
    split = args.split

    print("=" * 100)
    print("统一测试（所有训练权重 × 同一公共测试集）")
    print(f"测试集   : {root}")
    print(f"权重目录 : {weights_dir}")
    print(f"输出目录 : {out_dir}")
    print(f"口径     : IoU >= {args.match_iou}   conf={args.conf}   imgsz={args.imgsz}   split={split}")
    print(f"实现     : {_EVAL_SCRIPT.name}（ultralytics {_LOCKED_VERSION}）")
    print("=" * 100)

    # ---- 1. 收集权重 ----
    if args.weights:
        weight_paths = [Path(w).expanduser() for w in args.weights]
    elif weights_dir.is_dir():
        weight_paths = sorted(
            p for p in weights_dir.iterdir()
            if p.is_file() and p.suffix.lower() == ".pt"
        )
    else:
        weight_paths = []
    if not weight_paths:
        print(f"[STOP] 没有找到权重：{weights_dir}")
        return

    # ---- 2. 收集测试图片 ----
    rgb_map = stem_map(root / "rgb" / "images" / split)
    rgbd_map = stem_map(root / "rgbd" / "images" / split)
    if not rgb_map and not rgbd_map:
        print(f"[STOP] 测试集里没有图片：{root}")
        return
    stems = sorted(set(rgb_map) & set(rgbd_map)) if (rgb_map and rgbd_map) \
        else sorted(rgb_map or rgbd_map)
    if not stems:
        print("[STOP] rgb/ 与 rgbd/ 没有共同的 stem")
        return
    label_dir = (root / "rgb" / "labels" / split)
    if not label_dir.is_dir():
        label_dir = root / "rgbd" / "labels" / split
    if not label_dir.is_dir():
        print(f"[STOP] 找不到标签目录：{root}\\rgb\\labels\\{split}")
        return

    print(f"测试图片 : rgb={len(rgb_map)}，rgbd={len(rgbd_map)}，可用 stem={len(stems)}")
    print(f"标签目录 : {label_dir}")

    # ---- 3. 加载模型（按通道选图源）----
    models: list[dict[str, Any]] = []
    for weights in weight_paths:
        try:
            model, channels, head = load_model(weights)
        except Exception as exc:  # noqa: BLE001
            print(f"[跳过] {weights.name} 加载失败: {type(exc).__name__}: {exc}")
            continue
        if channels == 3 and not rgb_map:
            print(f"[跳过] {weights.name} 是 3 通道，但测试集缺少 rgb/")
            continue
        if channels == 4 and not rgbd_map:
            print(f"[跳过] {weights.name} 是 4 通道，但测试集缺少 rgbd/")
            continue
        models.append({"name": weights.stem, "path": weights, "model": model,
                       "channels": channels, "head": head})
        print(f"已加载: {weights.stem:22s} {channels}ch   head={head}")

    if not models:
        print("[STOP] 没有可用的权重")
        return

    # ---- 4. 逐图推理 ----
    rows: list[dict[str, Any]] = []
    for index, stem in enumerate(stems, start=1):
        label_path = label_dir / f"{stem}.txt"
        if not label_path.is_file():
            continue
        row: dict[str, Any] = {"image": stem}
        for item in models:
            name = item["name"]
            image_path = (rgb_map if item["channels"] == 3 else rgbd_map).get(stem)
            if image_path is None:
                row[f"{name}_matched"] = False
                row[f"{name}_iou"] = 0.0
                row[f"{name}_ms"] = None
                row[f"{name}_nme"] = None
                for k in range(KEYPOINT_COUNT):
                    row[f"{name}_k{k}_px"] = None
                continue
            try:
                image = read_image(image_path, item["channels"])
                height, width = image.shape[:2]
                gt = ev.load_pose_label(label_path, width, height)
                started = time.perf_counter()
                result = ev.run_pose_model(item["model"], image, args.conf, args.imgsz)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                pred = ev.find_best_prediction(result, gt["box"], args.match_iou)
                row[f"{name}_matched"] = bool(pred["matched"])
                row[f"{name}_iou"] = round(float(pred["iou"]), 6)
                row[f"{name}_ms"] = round(elapsed_ms, 2)
                if not pred["matched"]:
                    row[f"{name}_nme"] = None
                    for k in range(KEYPOINT_COUNT):
                        row[f"{name}_k{k}_px"] = None
                    continue
                nme_result = ev.calculate_nme(gt["box"], gt["keypoints"], pred["keypoints"])
                row[f"{name}_nme"] = float(nme_result["nme"])
                pixel_errors = ev.extract_keypoint_pixel_errors(nme_result, KEYPOINT_COUNT)
                for k, value in enumerate(pixel_errors):
                    row[f"{name}_k{k}_px"] = None if value is None else round(float(value), 4)
            except Exception as exc:  # noqa: BLE001
                print(f"  [跳过] {stem} / {name}: {type(exc).__name__}: {exc}")
                row[f"{name}_matched"] = False
                row[f"{name}_iou"] = 0.0
                row[f"{name}_ms"] = None
                row[f"{name}_nme"] = None
                for k in range(KEYPOINT_COUNT):
                    row[f"{name}_k{k}_px"] = None
        rows.append(row)
        if index % 20 == 0 or index == len(stems):
            print(f"  进度 {index}/{len(stems)}", flush=True)

    if not rows:
        print("[STOP] 没有可评估的样本")
        return

    # ---- 5. 写 per_image ----
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames: list[str] = ["image"]
    for item in models:
        name = item["name"]
        fieldnames += [f"{name}_matched", f"{name}_iou", f"{name}_ms", f"{name}_nme"]
        fieldnames += [f"{name}_k{k}_px" for k in range(KEYPOINT_COUNT)]

    per_image = out_dir / "per_image.csv"
    with per_image.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # ---- 6. 汇总（分母 = 测试集全部图片，公共集全量口径）----
    summary: list[dict[str, Any]] = []
    for item in models:
        name = item["name"]
        matched_rows = [r for r in rows if bool(r[f"{name}_matched"])]
        entry: dict[str, Any] = {
            "model": name,
            "channels": item["channels"],
            "head": item["head"],
            "weights": str(item["path"]),
            "matched": len(matched_rows),
            "total": len(rows),
            "match_rate": round(len(matched_rows) / len(rows), 4),
            "nme": mean_of([r[f"{name}_nme"] for r in rows]),
            "avg_ms": mean_of([r[f"{name}_ms"] for r in rows]),
        }
        for k in range(KEYPOINT_COUNT):
            entry[f"k{k}_px"] = mean_of([r[f"{name}_k{k}_px"] for r in rows])
        summary.append(entry)

    summary_fields = ["model", "channels", "head", "matched", "total", "match_rate",
                      "nme", "avg_ms"] + [f"k{k}_px" for k in range(KEYPOINT_COUNT)]
    summary_csv = out_dir / "summary.csv"
    with summary_csv.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=summary_fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary)

    (out_dir / "run_config.json").write_text(
        json.dumps({
            "dataset_root": str(root), "split": split,
            "match_iou": args.match_iou, "conf": args.conf, "imgsz": args.imgsz,
            "total_images": len(rows),
            "weights": [{"name": m["name"], "path": str(m["path"]),
                         "channels": m["channels"], "head": m["head"]} for m in models],
            "ultralytics": _LOCKED_VERSION,
            "eval_impl": _EVAL_SCRIPT.name,
        }, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")

    # ---- 7. 终端对比表 ----
    print("\n" + "=" * 100)
    print(f"对比表（测试集 = {root.name}/{split}，共 {len(rows)} 张，NME 分母 = 全部图片）")
    print("=" * 100)
    print(f"{'模型':24s} {'通道':>4s} {'命中':>10s} {'NME':>10s} {'平均耗时':>10s}")
    for e in summary:
        nme_text = "-" if e["nme"] is None else f"{e['nme']:.6f}"
        ms_text = "-" if e["avg_ms"] is None else f"{e['avg_ms']:.2f}ms"
        print(f"{e['model']:24s} {str(e['channels']) + 'ch':>4s} "
              f"{e['matched']:>4d}/{e['total']:<5d} {nme_text:>10s} {ms_text:>10s}")

    print("\nK0~K6 平均像素误差（分母 = 全部图片）：")
    print(f"{'模型':24s} " + " ".join(f"{'K' + str(k):>8s}" for k in range(KEYPOINT_COUNT)))
    for e in summary:
        cells = " ".join(
            ("-" if e[f"k{k}_px"] is None else f"{e[f'k{k}_px']:.2f}").rjust(8)
            for k in range(KEYPOINT_COUNT)
        )
        print(f"{e['model']:24s} {cells}")

    # ---- 8. 一致性提醒 ----
    incomplete = [e for e in summary if e["matched"] < e["total"]]
    if incomplete:
        print("\n[警告] 以下模型在测试集上有未命中的图片 —— 它们的 NME 不是在"
              "「全部图片」上算的，与其他模型不可直接比较：")
        for e in incomplete:
            print(f"        - {e['model']}: 命中 {e['matched']}/{e['total']}"
                  f"（若要严格对比，请把该权重纳入公共测试集筛选后重跑）")

    print(f"\n结果文件:\n  {per_image}\n  {summary_csv}\n  {out_dir / 'run_config.json'}")


if __name__ == "__main__":
    main()
```

### 3.3 `yolov8_rgbd_detection/YJJ_Pose_Scripts/04_eval/eval_rgb_vs_rgbd_nme.py` — test_all 调用的 4 个核心函数全文

调用关系：`test_all.py` 先 `import eval_rgb_vs_rgbd_nme as ev`，逐图调用
`ev.load_pose_label` → `ev.run_pose_model` → `ev.find_best_prediction` → `ev.calculate_nme` → `ev.extract_keypoint_pixel_errors`。

```python
def load_pose_label(label_path: Path, image_width: int, image_height: int) -> dict:
    """读取单目标 YOLO Pose 标签；格式 class cx cy w h k0x k0y v0 ...；坐标保持 float。"""
    if not label_path.exists():
        raise FileNotFoundError(f"GT label 不存在: {label_path}")
    lines = [line.strip() for line in label_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) != 1:
        raise ValueError(f"当前单张 NME 测试只支持 1 个 GT 实例，实际发现 {len(lines)} 个: {label_path}")
    parts = list(map(float, lines[0].split()))
    if len(parts) < 8:
        raise ValueError(f"Pose label 字段数量不足: {label_path}")
    cls_id, cx, cy, bw, bh = parts[:5]
    keypoint_values = parts[5:]
    if len(keypoint_values) % 3 != 0:
        raise ValueError(f"关键点字段无法按 x y v 分组: {label_path}")
    keypoints = np.asarray(keypoint_values, dtype=np.float64).reshape(-1, 3)
    x1 = (cx - bw / 2.0) * image_width
    y1 = (cy - bh / 2.0) * image_height
    x2 = (cx + bw / 2.0) * image_width
    y2 = (cy + bh / 2.0) * image_height
    gt_box = np.asarray([x1, y1, x2, y2], dtype=np.float64)
    gt_keypoints = keypoints.copy()
    gt_keypoints[:, 0] *= image_width
    gt_keypoints[:, 1] *= image_height
    return {"class_id": int(cls_id), "box": gt_box, "keypoints": gt_keypoints}


def run_pose_model(model: YOLO, image: np.ndarray, conf_threshold: float, imgsz: int):
    """保持当前项目的基础推理方式。"""
    results = model(image, conf=conf_threshold, imgsz=imgsz, rect=False,
                    augment=False, verbose=False)
    return results[0]


def find_best_prediction(result, gt_box, match_iou_threshold: float) -> dict:
    """不默认取第 0 个 prediction；取与 GT bbox IoU 最大的预测实例。"""
    output = {"matched": False, "index": None, "box": None, "keypoints": None,
              "confidence": None, "iou": 0.0}
    if result.boxes is None or len(result.boxes) == 0:
        return output
    if result.keypoints is None or len(result.keypoints) == 0:
        return output
    pred_boxes = result.boxes.xyxy.cpu().numpy().astype(np.float64)
    best_index = None
    best_iou = -1.0
    for index, pred_box in enumerate(pred_boxes):
        current_iou = calculate_iou(gt_box, pred_box)
        if current_iou > best_iou:
            best_iou = current_iou
            best_index = index
    if best_index is None:
        return output
    output["index"] = int(best_index)
    output["box"] = pred_boxes[best_index]
    output["iou"] = float(best_iou)
    if result.boxes.conf is not None:
        output["confidence"] = float(result.boxes.conf[best_index].cpu().item())
    if best_iou < match_iou_threshold:
        return output
    keypoint_data = result.keypoints.data[best_index].cpu().numpy().astype(np.float64)
    output["matched"] = True
    output["keypoints"] = keypoint_data
    return output


def calculate_nme(gt_box, gt_keypoints, pred_keypoints) -> dict:
    """NME = mean(visibility>0 的点的 |pred-gt| / GT bbox 对角线)。"""
    if len(gt_keypoints) != len(pred_keypoints):
        raise ValueError(f"GT / Pred 关键点数量不同: {len(gt_keypoints)} != {len(pred_keypoints)}")
    bbox_diagonal = calculate_bbox_diagonal(gt_box)
    if bbox_diagonal <= 0:
        raise ValueError("GT bbox diagonal <= 0，无法计算 NME")
    pixel_errors, normalized_errors, valid_indices = [], [], []
    for index in range(len(gt_keypoints)):
        gt_x, gt_y, visibility = gt_keypoints[index]
        if visibility <= 0:
            continue
        pred_x, pred_y = pred_keypoints[index][0], pred_keypoints[index][1]
        pixel_error = float(np.sqrt((pred_x - gt_x) ** 2 + (pred_y - gt_y) ** 2))
        normalized_error = pixel_error / bbox_diagonal
        valid_indices.append(index)
        pixel_errors.append(pixel_error)
        normalized_errors.append(normalized_error)
    if not normalized_errors:
        raise ValueError("没有可用于 NME 的有效 GT 关键点")
    return {"bbox_diagonal": bbox_diagonal, "valid_indices": valid_indices,
            "pixel_errors": pixel_errors, "normalized_errors": normalized_errors,
            "mean_pixel_error": float(np.mean(pixel_errors)),
            "nme": float(np.mean(normalized_errors))}


def extract_keypoint_pixel_errors(nme_result, keypoint_count: int) -> list:
    """从 NME 结果取每个点像素误差；无效点/未匹配为 None。"""
    pixel_errors = [None] * keypoint_count
    if nme_result is None:
        return pixel_errors
    for index, pixel_error in zip(nme_result["valid_indices"], nme_result["pixel_errors"]):
        if 0 <= index < keypoint_count:
            pixel_errors[index] = float(pixel_error)
    return pixel_errors
```

（`calculate_iou` / `calculate_bbox_diagonal` 为该脚本顶部 19–59 行的标准实现：xyxy 交并比、对角线 `sqrt(w²+h²)`。）

### 3.4 `MultiYoloRGB/surgery_r2.py`（164 行，全文）

```python
r"""第二轮「模型缝合」用到的结构改动，全部集中在这一个文件里。

为什么单独一个文件：ultralytics 在 `Model.train()` 里会拿 `model.yaml` 重建一遍网络
（见 `ultralytics/engine/model.py` 的 `Model.train` 尾部），所以直接改 `YOLO(...).model`
会在训练开始时被丢掉。唯一稳的插入点是自定义 Trainer 的 `get_model()`：
它在 `setup_model()` 里被调用，早于 `build_optimizer()` 和 `ModelEMA()`，
所以在这个时间点加进去的层，优化器和 EMA 都认。

用法（由 train_r2.py 调，不直接跑）：
    python train_r2.py --surgery s6 ...

三种取值：
    none  不改，就是基准模型
    s5    深度通道可学习缩放，初值 1.0（对照组，见下面注释）
    s6    零门控深度支路，初值 0（真正加参数的版本）

术语：
    第 4 通道 = 深度通道。手背编码把 1100~1850mm 压成 1~254，0 表示这个像素测不到。
"""

import sys

import torch
import torch.nn as nn

from ultralytics.models.yolo.pose.train import PoseTrainer
from ultralytics.nn.modules.conv import Conv

sys.stdout.reconfigure(encoding="utf-8")


class DepthScale(nn.Module):
    """把 4 个输入通道各乘一个可学习系数，第 4 个（深度）从 1.0 开始。

    这是一个**对照组**，不是创新点，必须说清楚：

        输入 x 先乘系数 s 再进卷积，等价于把卷积权重的第 j 列乘 s_j。
        也就是说它没有增加任何表达能力，只是换了一种写法——
        它跑出来的成绩应该和基准几乎一样，用来证明"手术本身没把模型改坏"。

    之所以还是留着：论文里需要这样一个"改了但理论上等价"的对照，
    否则别人会问"你那点提升是不是只是重新参数化带来的"。
    """

    def __init__(self, base_conv, channels=4, depth_index=3, init=1.0):
        super().__init__()
        self.base = base_conv
        weight = torch.ones(channels)
        weight[depth_index] = init
        self.scale = nn.Parameter(weight.view(1, channels, 1, 1))

    @property
    def conv(self):
        # 兼容：项目里好几个脚本靠 model[0].conv.weight 判断输入通道数
        # （test_all.py、train_r2.py、zero_depth_input_weight.py 等）。
        # 套了包装层之后 .conv 不在了，用这个属性转发回原卷积，一处改完全兼容。
        return self.base.conv

    def forward(self, x):
        return self.base(x * self.scale)


class DepthGateConv(nn.Module):
    """第 0 层卷积外面套一层：原卷积的输出 + 门控 × 一条只看深度的支路。

    为什么这么设计：

        · 深度现在只从第 0 层的 4 个输入通道进来一次，之后 350 多层全当普通图片处理，
          深度信息在深层已经被稀释没了。第一轮实测过：把第 1 层输出乘 0.5，
          误差掉 14.9%；删掉任何一层直接全崩——说明网络自己没学会该给深度多少权重。
        · 这里让深度单独走一条 1→c2 的小卷积，再乘一个初值为 0 的门控加回去。
          初值 0 意味着**训练起点与基准模型完全等价**，模型是"从基准出发往上加"，
          不是"换了个模型重新学"。这样变差就是真没用，变好就是干净提升。
        · 门控是一个标量，训练中自己长出来，最后可以直接读数当结论：
          "网络给深度支路分配了多大的权重"。

    参数增量：`1×c2×3×3` 卷积 + `2×c2` 的 BN + 1 个门控标量。
    26 的 c2=16，也就是 144 + 32 + 1 = 177 个参数。
    """

    def __init__(self, base_conv, c2, kernel=3, stride=2, gate_init=0.0):
        super().__init__()
        self.base = base_conv
        # 只吃第 4 通道（深度），尺寸与主卷积对齐：640 进、320 出
        self.depth = Conv(1, c2, k=kernel, s=stride)
        self.gate = nn.Parameter(torch.full((1,), float(gate_init)))

    @property
    def conv(self):
        # 同 DepthScale.conv：给 test_all.py 之类读 .conv 的脚本留个转发
        return self.base.conv

    def forward(self, x):
        out = self.base(x)
        # 取深度通道后单独提特征，再按门控加回去；门控为 0 时本层输出与基准逐位相同
        depth_feature = self.depth(x[:, 3:4])
        return out + self.gate.view(1, -1, 1, 1) * depth_feature


def _wrap_first_conv(model, kind):
    """把 model.model[0] 换成带手术的包装层，并把 ultralytics 需要的元数据原样抄过去。"""
    layers = model.model
    original = layers[0]
    channels_in = original.conv.weight.shape[1]
    channels_out = original.conv.weight.shape[0]

    if kind == "s5":
        wrapped = DepthScale(original, channels=channels_in, depth_index=3, init=1.0)
    elif kind == "s6":
        wrapped = DepthGateConv(original, c2=channels_out, kernel=3, stride=2, gate_init=0.0)
    else:
        raise ValueError(f"未知的 surgery: {kind}")

    # _predict_once 靠 i / f 决定这一层从谁那里拿输入、输出要不要存；
    # type 只用于打印网络结构表，np 是参数量，抄旧值即可（真参数量另算）
    for attr in ("i", "f", "type", "np"):
        if hasattr(original, attr):
            setattr(wrapped, attr, getattr(original, attr))
    layers[0] = wrapped
    return wrapped


def apply_surgery(model, kind):
    """在已建好的模型上做手术，返回一份可写进日志的说明。"""
    if kind in (None, "none"):
        return {"surgery": "none", "added_params": 0, "detail": "不改结构"}

    before = sum(p.numel() for p in model.parameters())
    wrapped = _wrap_first_conv(model, kind)
    after = sum(p.numel() for p in model.parameters())

    if kind == "s5":
        detail = "第 4 通道乘可学习系数，初值 1.0（数学上等价于缩放第 0 层权重第 4 列）"
    else:
        detail = f"第 0 层后加零门控深度支路，门控初值 {wrapped.gate.item():.1f}"

    return {
        "surgery": kind,
        "added_params": after - before,
        "total_params": after,
        "detail": detail,
        "first_layer": type(wrapped).__name__,
    }


def make_trainer(kind):
    """造一个绑定了某种手术的 PoseTrainer 子类。

    ultralytics 的 `Model.train()` 会调 `trainer.get_model(weights=..., cfg=...)` 重建网络，
    这是唯一能在"重建之后、建优化器之前"加层的钩子。
    """

    class SurgeryPoseTrainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            info = apply_surgery(model, kind)
            print(
                f"[surgery] {info['surgery']}: 新增参数 {info['added_params']:,}"
                f"，总参数 {info.get('total_params', 0):,} —— {info['detail']}"
            )
            return model

    return SurgeryPoseTrainer
```

### 3.5 4 通道数据加载与深度编码（`MultiYoloRGB/build_hand_r2.py` 关键函数，全文）

没有自定义 Dataset 类——4 通道 PNG 直接由 ultralytics 按 `channels: 4` + `rgbd: true` 读；自定义代码集中在"造数据"这一步：

```python
CLASS_NAME = "hand"        # 数据集只有一个类别：手掌
KPT = 7                    # 每只手 7 个关键点
DEPTH_LOW = 1100.0         # 深度有效下限（毫米）
DEPTH_HIGH = 1850.0        # 深度有效上限（毫米）
VAL_COUNT = 30             # 验证集帧数
VAL_EVERY = 6              # 从合并序列里每隔几帧抽一帧做验证

# 每个 session 在入库前要做的关键点重排；None 表示原顺序就是 s1 体系
PERM = {
    "session1_200146": None,
    "session3_200348": [1, 0, 2, 4, 3, 5, 6],   # s3：K0↔K1、K3↔K4
    "session5_200946": None,
}
TEST_SESSION = "session5_200946"
TRAIN_SESSIONS = ["session1_200146", "session3_200348"]


def load_depth_mm(npy_path, mode):
    """读一张深度图并返回毫米值（洞已按 mode 处理过）。"""
    d = np.load(str(npy_path))
    if d.ndim == 3:
        d = d[..., 0]
    d = d.astype(np.float64)
    if mode == "filtered":
        return d                                   # 上游已填平，直接用
    invalid = (d == 0) | (d == 65535)
    if not invalid.any():
        return d
    if mode in ("raw", "zero"):
        filled = d.copy()
        filled[invalid] = 0.0                      # 洞留 0，编码时会变成 ch4=0
        return filled
    valid = ~invalid
    if not valid.any():
        return np.zeros_like(d)
    if mode == "median":
        filled = d.copy()
        filled[invalid] = float(np.median(d[valid]))
        return filled
    if mode == "inpaint":
        src = d.astype(np.float32).copy()
        src[invalid] = 0.0
        mask = invalid.astype(np.uint8) * 255
        fixed = cv2.inpaint(src, mask, 3, cv2.INPAINT_TELEA)
        fixed[~invalid] = d[valid]                 # 洞以外的像素原样还回去
        return fixed.astype(np.float64)
    raise ValueError(f"未知的 depth 模式: {mode}")


def encode_mm(d, low, high):
    """毫米深度 → 0~255；无效像素（0 / 65535）留 0，其余按区间线性映射。"""
    invalid = (d == 0) | (d == 65535)
    clipped = np.clip(d, low, high)
    ch4 = np.zeros(d.shape, dtype=np.float64)
    ch4[~invalid] = 1.0 + (clipped[~invalid] - low) * 254.0 / (high - low)
    # 截断而不是四舍五入：第一轮数据集实测就是用截断生成的，这里必须对齐
    return np.clip(ch4, 0, 255).astype(np.uint8)


def fuse_ch4(npy_path, gen_ch4, low, high):
    """洞以外用真实深度的编码值，洞里换成对齐到同一尺度的生成值（取长补短）。
    在洞以外最小二乘拟合 a,b 使 (a·生成+b)≈真实编码值，再填洞。"""
    d = load_depth_mm(npy_path, "raw")
    invalid = (d == 0) | (d == 65535)
    real_ch4 = encode_mm(d, low, high)
    stat = {"hole_pct": float(invalid.mean() * 100)}
    if not invalid.any():
        return real_ch4, {**stat, "fit_ok": True, "note": "这一帧没有洞"}
    valid = ~invalid
    if valid.sum() < 50:
        return np.clip(gen_ch4.astype(np.float64), 1, 255).astype(np.uint8), \
               {**stat, "fit_ok": False, "note": "洞以外像素太少"}
    xs = gen_ch4[valid].astype(np.float64)
    ys = real_ch4[valid].astype(np.float64)
    if xs.std() < 1e-6:
        return real_ch4, {**stat, "fit_ok": False, "note": "生成深度没有起伏"}
    a, b = np.polyfit(xs, ys, 1)
    aligned = np.clip(np.rint(a * gen_ch4.astype(np.float64) + b), 1, 255)
    out = real_ch4.copy()
    out[invalid] = aligned[invalid].astype(np.uint8)
    return out, {**stat, "fit_ok": True, "a": float(a), "b": float(b),
                 "hole_saturated_pct": float((out[invalid] == 255).mean() * 100)}
```

写入逻辑：`cv2.imwrite(rgb/...jpg, bgr)` + `cv2.imwrite(rgbd/...png, np.dstack([bgr, ch4]))`（4 通道必须 PNG）；标签以 s1 体系写入 rgb/rgbd 各一份；yaml 由 `build_yaml()` 生成（`channels: 4` / `kpt_shape: [7, 3]` / `rgbd: true`）。
完整脚本 425 行，路径 `MultiYoloRGB\build_hand_r2.py`。

---

## 4. 实验总台账（来自 `runs/r2_eval/all_runs.csv` + args.yaml + results.csv）

说明：全部评测集 = `hand_r2` 的 test 89 张（跨人 session5），config `conf=0.05, imgsz=640, IoU≥0.50`。
"评测加载权重"全部为 `best.pt`（逐实验 `run_config.json` 的 `weights[].path` 核实）。
"best.pt 来自第几轮" = `results.csv` 里 `fitness = 0.1*mAP50(B)+0.9*mAP50-95(B)` 最大的 epoch（0-based），即 ultralytics 存 best 的判据。
参数量/GFLOPs 来自训练日志 `YOLO26n-pose summary: 363 layers, 2,914,908 parameters, 7.2 GFLOPs`（26）/ `YOLOv8n-pose: 3,109,404 / 8.6`（v8）/ `YOLO11n-pose: 2,688,396 / 6.9`（11）。

| 实验代号 | 变量说明 | seed | epochs/patience | 评测加载 | best.pt来自第几轮(0-based) | 3-seed NME 均值 ± std | 各 seed NME | 命中 | 参数量/GFLOPs |
|---|---|---|---|---|---|---|---|---|---|
| BASE-v8 | 基准原生 npy，3 代对比 | 0/1/2 | 120/20 | best.pt | 46/39/47 | 0.034728 ± 0.005553 | .028466/.039051/.036668 | 89/89 ×3 | 3,109,404 / 8.6 |
| BASE-11 | 同上 | 0/1/2 | 120/20 | best.pt | 47/38/35 | 0.038397 ± 0.010692 | .036882/.049765/.028542 | 89/89 ×3 | 2,688,396 / 6.9 |
| BASE-26 | **基准（26，最常用）** | 0/1/2 | 120/20 | best.pt | 37/51/58 | **0.030919 ± 0.006165** | .037932/.028471/.026354 | 89/89 ×3 | 2,914,908 / 7.2 |
| C1 | 滤波 filter_depth.py | 0/1/2 | 120/20 | best.pt | 40/33/44 | 0.040188 ± 0.005739 | .042615/.033634/.044315 | 89/89 ×3 | 2,914,908 / 7.2 |
| C3 | 洞里填中位数 | 0/1/2 | 120/20 | best.pt | 33/29/45 | 0.036513 ± 0.007421 | .045035/.033028/.031476 | 89/89 ×3 | 2,914,908 / 7.2 |
| C4 | cv2.inpaint 填洞 | 0/1/2 | 120/20 | best.pt | 38/24/19 | 0.039149 ± 0.007387 | .044338/.030692/.042418 | 89/89 ×3 | 2,914,908 / 7.2 |
| D1 | 缩窄编码 1200~1700 | 0/1/2 | 120/20 | best.pt | 57/104/33 | 0.035902 ± 0.002109 | .035411/.034082/.038214 | 89/89 ×3 | 2,914,908 / 7.2 |
| C6 | 纯生成深度 | 0/1/2 | 120/20 | best.pt | 52/33/53 | 0.040894 ± 0.004503 | .045981/.037416/.039287 | 89/89 ×3 | 2,914,908 / 7.2 |
| C5 | 融合（洞外真实+洞里生成） | 0/1/2 | 120/20 | best.pt | 56/54/72 | 0.032182 ± 0.004433 | .029092/.030193/.037261 | 89/89 ×3 | 2,914,908 / 7.2 |
| S5 | 结构：深度通道可学习缩放（数学等价对照） | 0/1/2 | 120/20 | best.pt | 24/41/37 | 0.035615 ± 0.004893 | .040094/.030393/.036359 | 89/89 ×3 | 2,914,908 / 7.2 |
| S6 | 结构：零门控深度支路 | 0/1/2 | 120/20 | best.pt | 66/43/31 | 0.035384 ± 0.001945 | .037097/.035785/.033271 | 89/89 ×3 | 2,914,908 / 7.2 |
| R3 | 拿掉深度（3ch RGB） | 0/1/2 | 120/20 | best.pt | 59/48/85 | 0.033483 ± 0.008241 | .030313/.042838/.027298 | 89/89 ×3 | 2,914,764 / 7.2 |
| P176 | 加数据 146→176 | 0/1/2 | 120/120 | best.pt | 117/105/117 | 0.032434 ± 0.003748 | .034467/.028109/.034725 | 89/89 ×3 | 2,914,908 / 7.2 |
| E120 | 关早停跑满 120 轮 | 0/1/2 | 120/**120** | best.pt | 116/99/110 | **0.029586 ± 0.000374** | .029975/.029556/.029228 | 89/89 ×3 | 2,914,908 / 7.2 |
| SOUP | E120 三 seed 权重直接平均 | — | — | best.pt（平均后） | 未找到 | 0.189285（单模型，非 3-seed） | 0.189285 | 89/89 | 与 26 相同 |

补充：`summary_by_condition.csv` 里 C5 的旧值（均值 0.033180 / s2=0.040254）与 `all_runs.csv` + per-exp `summary.csv`（s2=0.037261）不一致。本台账以 `all_runs.csv` 与各实验 `summary.csv` 为准（两者一致）。

---

## 5. 两个紧急核查项（只读脚本实测结果）

### 核查 1：E120 / S5 / S6 评测加载 best 还是 last + best.pt 来自第几轮

结论：**9 个实验评测时加载的全部是 `best.pt`**（各 `runs/r2_eval/<实验>/run_config.json` 的 `weights[0].path` 均以 `best.pt` 结尾）。
注意：这些实验的 `best.pt` 与 `last.pt` **字节数完全相同但 md5 不同**（例如 e120_s0 两边都是 6,281,134 字节，md5(best)=6ecfe4ee0936，md5(last)≠best）→ 早先"best 就是 last"的推断是错的，best 确实按 fitness 选过轮次。

| 实验 | 加载 | 训练轮数 | best.pt 来自第几轮(0-based) | best_fitness |
|---|---|---|---|---|
| e120_26_s0 | best.pt | 120 | 116 | 0.975542 |
| e120_26_s1 | best.pt | 120 | 99 | 0.983039 |
| e120_26_s2 | best.pt | 120 | 110 | 0.946967 |
| s5_26_s0 | best.pt | 44 | 24 | 0.910670 |
| s5_26_s1 | best.pt | 61 | 41 | 0.928292 |
| s5_26_s2 | best.pt | 57 | 37 | 0.942521 |
| s6_26_s0 | best.pt | 86 | 66 | 0.944042 |
| s6_26_s1 | best.pt | 63 | 43 | 0.941144 |
| s6_26_s2 | best.pt | 51 | 31 | 0.952583 |

（checkpoint 的 `epoch` 字段读出来是 -1，不可靠；上表轮数由 `results.csv` 的 fitness argmax 推出。）

### 核查 2：S5 / S6 3-seed NME + S6 gate 终值

| 条件 | s0 | s1 | s2 | 均值 | 相对基准 D0(0.030919) |
|---|---|---|---|---|---|
| S5（数学等价对照） | 0.040094 | 0.030393 | 0.036359 | **0.035615**（+15.19%） | 变差 |
| S6（零门控支路） | 0.037097 | 0.035785 | 0.033271 | **0.035384**（+14.44%） | 变差 |

**S6 gate 标量终值**（从 `best.pt` 的 `model.state_dict()` 键 `model.0.gate` 读出）：
- s0: **-0.0007605552673339844**
- s1: **-0.0008349418640136719**
- s2: **+0.0030193328857421875**

三个 gate 都接近 0（量级 10⁻³），说明门控支路基本没长起来。S5 无 gate 键（对照，符合预期）。
结合 S5 也是 +15% 这一数学等价对照，结论：**+14~15% 是重训噪声，不是结构收益**。

---

## 6. 未解决的报错、限制条件、待确认事项

1. **"跑赢"线未定义**：用户要求"穷举到跑赢初始模型 0.030919 为止"。目前 E120 均值 0.029586 低 4.31%，但同 seed 配对方向不一致（−20.98%/+3.81%/+10.91%），按噪声纪律（<10% 当噪声）不算"跑赢"。需架构师/用户定通过线（例如"3 seed 全部优于基准且均值降幅 ≥10%"）。
2. **未用 session**：`Resource\hand_back\raw\` 12 个 session 里，只有 s1(75 标签)、s3(101)、s5(89) 进了数据集；**s2 有 68 个标签但是左手、标注方案不同，已排除**；s4/s6/s7/s8/s9/s10/s11/s12 共 **886 帧图+npy 但 0 标签**（未标注，D5 扩充方向卡在这里）。
3. **算力/时间**：单卡 RTX 4080 SUPER；120 轮 patience=120 约 29 分钟/次；3 路并行实测安全（显存 7.4 GB / 16 GB）；6 路曾因重复进程冲突失败，未验证稳定。
4. **验证集 mAP50(B) 饱和 0.995**：手背验证集几乎所有模型都饱和，早停 fitness 与真实 NME 的 Pearson r = −0.2020（几乎不相关）→ 早停选点本身是噪声源（E120 关早停后种子跨度从 43.9% 塌到 2.55%）。这是当前最重要的发现。
5. **C5 数字口径冲突**：`summary_by_condition.csv`（旧）与 `all_runs.csv`+`summary.csv`（新）的 C5 s2 不同（0.040254 vs 0.037261）。本 handoff 采用后者；建议架构师确认以哪份为准并统一。
6. **checkpoint epoch 字段不可靠**：`torch.load(best.pt)['epoch']` = −1，best 来自第几轮只能从 results.csv 反推。
7. **权重平均已证伪**：`soup_e120.py` 把 E120 三个 seed 直接平均得到 0.189285（6.4 倍差），根因是输出头 `model.23.*` 的 bias 三个 seed 符号随机、平均抵消。不要再用朴素平均。
8. **git 状态**：本地有 8 个已跟踪文件修改 + 一批未跟踪文件（探针脚本、`demo_training.py`、讲解 drawio、动画素材、soup 权重）未提交；last commit `5ec8082`。推送命令：`git -c http.proxy=http://127.0.0.1:7899 -c https.proxy=http://127.0.0.1:7899 -c credential.helper=wincred push origin master`（需显式授权）。
9. **一次性探针脚本可删**：`_probe_handoff.py`、`_probe_handoff2.py`、`_probe_handoff3.py`、`_probe_ledger.py`、`_probe_bestepoch_all.py`（均为只读核查用）。
10. **未做的候选**：D2（uint16 编码）、D3（5 通道）、D4（深度专用增强）、D5（扩数据，卡在标注）。按项目约定"方向 1 全部验完才进方向 2"，但 S5/S6（方向 2）已提前跑完两个且无收益。
