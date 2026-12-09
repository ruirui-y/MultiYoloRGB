r"""第 10 轮：跨骨干版 S8（DH-CA）训练脚本 —— YOLOv8n-pose / YOLO11n-pose / YOLO26n-pose。

与 train_s8.py 的唯一区别：注入层号不写死 16/19，而是开跑前由
s8_generic.apply_s8_generic 解析该骨干 Pose head 的 f 字段 + 实测特征图尺寸得到 P3/P4。
其余（5 通道在线 Dataset、超参、训练口径）与 E120 / 第 4 轮 S8 逐项一致。

用法：
    python train_s8_generic.py --backbone v8 --name r10_v8_s8_s0 --seed 0
    python train_s8_generic.py --weights yolo11_4ch/yolo11n-pose_4ch.pt --name r10_v11_s8_s0 --seed 0
"""

import argparse
import sys

from ultralytics import YOLO

sys.stdout.reconfigure(encoding="utf-8")

import s8_generic  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="跨骨干 DH-CA（S8）5 通道训练")
    p.add_argument("--backbone", default=None, choices=["v8", "v11", "v26"],
                   help="按代号取 4 通道起点权重；与 --weights 二选一")
    p.add_argument("--weights", default=None, help="直接指定 4 通道起点权重路径")
    p.add_argument("--data", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=120)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs/train_r2")
    p.add_argument("--reduction", type=int, default=8)
    p.add_argument("--mode", default="full", choices=["full", "id", "nogen", "open"])
    # 第 10 轮指令：alpha 初值 0.0（模块起点即精确恒等）；老口径（第 4~6 轮）是 0.1
    p.add_argument("--alpha-init", type=float, default=0.0,
                   help="alpha 初值；0.0 = 起点恒等（第 10 轮口径），0.1 = 第 4~6 轮口径")
    p.add_argument("--gate-amp", type=float, default=0.25,
                   help="门控幅度上限（scale ∈ 1 ± gate-amp）；第 4~6 轮是 0.25")
    return p.parse_args()


def main():
    args = parse_args()
    if not args.weights and not args.backbone:
        raise SystemExit("必须给 --backbone 或 --weights 之一")
    weights = args.weights or str(s8_generic.BACKBONE_WEIGHTS[args.backbone])

    print("=" * 62)
    print(f"跨骨干 DH-CA  实验名 {args.name}  种子 {args.seed}  卡 {args.device}  模式 {args.mode}")
    print(f"数据   {args.data}")
    print(f"起点   {weights}")
    print(f"门控   alpha_init={args.alpha_init}  gate_amp={args.gate_amp}")
    print("=" * 62)

    model = YOLO(weights, task="pose")
    actual = model.model.model[0].conv.weight.shape[1]
    print(f"起点卷积输入通道: {actual}（DH-CA 外部吃 5 通道，Stem 内部只吃 4 通道）")
    assert actual == 4, f"起点必须是 4 通道权重，实际 {actual}"

    trainer = s8_generic.make_generic_trainer(
        reduction=args.reduction, mode=args.mode,
        alpha_init=args.alpha_init, amp=args.gate_amp,
    )
    print(f"结构手术: s8_generic（动态解析 P3/P4 + CleanStemCacheWrapper + DepthHoleCoordAttnWrapper×2, "
          f"reduction={args.reduction}, mode={args.mode}）")

    use_device = "cpu" if args.device == "cpu" else str(args.device)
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
        # 与 E120 逐项一致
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
