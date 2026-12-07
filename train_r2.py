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
