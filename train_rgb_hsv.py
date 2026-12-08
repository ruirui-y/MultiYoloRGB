r"""RGB-only HSV 增强训练（E120 口径）。

背景：ultralytics 8.4.175 的 RandomHSV.apply_image 第 1512 行
    if img.shape[-1] != 3: return labels
对 4 通道图直接跳过 —— 所以直接把 hsv_h/s/v 设非 0 也不会增强前 3 通道。
本脚本在进程内 monkey-patch RandomHSV.apply_image：
  · 4 通道图：前 3 通道(BGR)做 HSV 增强，第 4 通道(深度)逐位原样写回；
  · 3 通道图：走原始逻辑。
不改 train_r2.py，不影响其它脚本。

用法：
    python train_rgb_hsv.py --selfcheck          # 只跑自检
    python train_rgb_hsv.py --data ... --weights ... --name ... --seed 0 ...   # 训练
"""

import argparse
import sys

import numpy as np
import cv2
import ultralytics
from ultralytics.data.augment import RandomHSV
from ultralytics import YOLO

sys.stdout.reconfigure(encoding="utf-8")

# ---- 保存原始 apply_image ----
_ORIG_APPLY = RandomHSV.apply_image


def _rgb_only_apply(self, labels, params=None):
    """只对前 3 通道做 HSV；第 4 通道(深度)逐位写回，绝不参与色彩增强。"""
    img = labels["img"]
    if img.shape[-1] == 4:
        orig_depth = img[:, :, 3].copy()          # 先存一份深度原值
        bgr = img[:, :, :3].copy()                # 前 3 通道单独拿出来
        _ORIG_APPLY(self, {"img": bgr}, params)   # 用原始 HSV 逻辑增强 BGR
        img[:, :, :3] = bgr                       # 写回前 3 通道
        img[:, :, 3] = orig_depth                 # 逐位写回第 4 通道
        return labels
    return _ORIG_APPLY(self, labels, params)


RandomHSV.apply_image = _rgb_only_apply
print(f"[rgb_hsv patch] RandomHSV.apply_image 已替换；ultralytics={ultralytics.__version__}")


def selfcheck():
    """对一张真实 4 通道训练图跑增强，断言第 4 通道不变、前 3 通道变化。"""
    from pathlib import Path
    import glob
    img_dir = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\datasets\hand_r2\rgbd\images\train")
    files = sorted(glob.glob(str(img_dir / "*.png")))
    assert files, f"训练图目录为空: {img_dir}"
    orig = cv2.imread(files[0], cv2.IMREAD_UNCHANGED)
    assert orig is not None and orig.ndim == 3 and orig.shape[2] == 4, f"不是 4 通道图: {files[0]}"
    aug = orig.copy()
    np.random.seed(0)                              # 固定随机便于复现
    aug = _rgb_only_apply(RandomHSV(0.015, 0.5, 0.3), {"img": aug})["img"]

    same_ch4 = bool(np.array_equal(aug[..., 3], orig[..., 3]))
    d = np.abs(aug[..., :3].astype(np.int16) - orig[..., :3].astype(np.int16))
    ch3_maxdiff = int(d.max())
    ch3_changed = int((d > 0).sum())
    print(f"[selfcheck] 图片: {files[0]}  shape={orig.shape} dtype={orig.dtype}")
    print(f"[selfcheck] 第4通道逐位不变 np.array_equal == {same_ch4}")
    print(f"[selfcheck] 前3通道最大像素差 = {ch3_maxdiff} (>0 即发生变化)")
    print(f"[selfcheck] 前3通道变化像素数 = {ch3_changed}")
    assert same_ch4, "第 4 通道被改动了！"
    assert ch3_maxdiff > 0, "前 3 通道没有发生任何变化！"
    print("[selfcheck] PASS")
    return same_ch4, ch3_maxdiff


def parse_args():
    p = argparse.ArgumentParser(description="RGB-only HSV 增强训练")
    p.add_argument("--selfcheck", action="store_true", help="只跑自检，不训练")
    p.add_argument("--data", help="数据配置 yaml 绝对路径")
    p.add_argument("--weights", help="4 通道起始权重 .pt")
    p.add_argument("--name", help="训练输出目录名")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=120)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--channels", type=int, default=4)
    p.add_argument("--project", default="runs/train_r2")
    p.add_argument("--hsv-h", type=float, default=0.015)
    p.add_argument("--hsv-s", type=float, default=0.5)
    p.add_argument("--hsv-v", type=float, default=0.3)
    return p.parse_args()


def main():
    args = parse_args()
    if args.selfcheck:
        selfcheck()
        return

    print("=" * 62)
    print(f"实验名 {args.name}   种子 {args.seed}   卡 {args.device}")
    print(f"数据   {args.data}")
    print(f"起点   {args.weights}")
    print(f"RGB-only HSV: h={args.hsv_h} s={args.hsv_s} v={args.hsv_v} (第4通道不动)")
    print("=" * 62)

    model = YOLO(args.weights, task="pose")
    first_conv = model.model.model[0].conv
    actual = first_conv.weight.shape[1]
    print(f"第一层卷积输入通道: {actual}")
    assert actual == args.channels, f"模型是 {actual} 通道，但这次要 {args.channels} 通道"

    use_device = "cpu" if args.device == "cpu" else str(args.device)
    model.train(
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
        mosaic=0.0,
        mixup=0.0,
        copy_paste=0.0,
        fliplr=0.0,
        flipud=0.0,
        degrees=10.0,
        translate=0.1,
        scale=0.2,
        shear=0.0,
        perspective=0.0,
        # 关键：传非 0，增强由 patch 后的 RandomHSV 只对前 3 通道生效
        hsv_h=args.hsv_h,
        hsv_s=args.hsv_s,
        hsv_v=args.hsv_v,
        lr0=0.0005,
        lrf=0.01,
        warmup_epochs=10,
    )
    print(f"\n训练完成，结果目录: {model.trainer.save_dir}")


if __name__ == "__main__":
    main()
