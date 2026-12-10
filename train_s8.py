r"""S8（DH-CA，5 通道）专用训练脚本。

不改 train_r2.py：S8 的第 0 层被 CleanStemCacheWrapper 包住，对外吃 5 通道
[B,G,R,real_d,fused_d]、对内只把前 4 路送进原版 conv0（fused_d 只做先验）。
所以：
  - checkpoint 里 conv0 仍是 4 通道 → train_r2.py 的 `--channels 5` 断言必失败
  - 必须走 s8_dh_ca.make_trainer() 注入 5 通道 Dataset + 结构手术

超参与 E120 逐项一致（epochs120 / patience120 / batch4 / imgsz640 / hsv0 /
fliplr0 / mosaic0 / lr0=5e-4 / lrf=0.01 / warmup10 / amp=False / workers0），
只把结构换成 S8、数据换成 5 通道在线拼。

用法：
    python train_s8.py --data <hand_r2/rgbd/data_rgbd.yaml> --weights <4ch起点.pt> \
        --name s8_dhca_26_s0 --seed 0
"""

import argparse
import sys

from ultralytics import YOLO

sys.stdout.reconfigure(encoding="utf-8")


def parse_args():
    p = argparse.ArgumentParser(description="S8 DH-CA 5 通道训练")
    p.add_argument("--data", required=True)
    p.add_argument("--weights", required=True)
    p.add_argument("--name", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=120)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs/train_r2")
    p.add_argument("--reduction", type=int, default=8)
    # 第 5 路生成深度的来源目录：不传就用 hand_r2_fuse（默认，行为不变）
    p.add_argument("--gen-images", default=None,
                   help="第 5 路生成深度的 images 根目录（如 hand_r2_semi_fuse/rgbd/images）")
    # 消融开关：默认 full，行为与第 4 轮逐位一致
    p.add_argument("--mode", default="full", choices=["full", "id", "nogen", "open"],
                   help="full=原逻辑 / id=关掉调制(scale≡1) / nogen=先验里生成深度置零 / "
                        "open=门控幅度 0.25→1.0、alpha 初值 0.25")
    return p.parse_args()


def main():
    args = parse_args()
    print("=" * 62)
    print(f"S8 DH-CA  实验名 {args.name}  种子 {args.seed}  卡 {args.device}  模式 {args.mode}")
    print(f"数据   {args.data}")
    print(f"起点   {args.weights}")
    print("=" * 62)

    model = YOLO(args.weights, task="pose")

    # 起点 conv0 必须是 4 通道（官方通用 4ch 改造权重）；S8 在外部接第 5 路
    actual = model.model.model[0].conv.weight.shape[1]
    print(f"起点卷积输入通道: {actual}（S8 外部吃 5 通道，Stem 内部只吃 4 通道）")
    assert actual == 4, f"S8 起点必须是 4 通道权重，实际 {actual}"

    # 5 通道在线 Dataset + 结构手术，全部集中在 s8_dh_ca.py
    import s8_dh_ca
    if args.gen_images:
        s8_dh_ca.set_fuse_images(args.gen_images)
    trainer = s8_dh_ca.make_trainer(reduction=args.reduction, mode=args.mode)
    print(f"结构手术: s8_dh_ca（CleanStemCacheWrapper + DepthHoleCoordAttnWrapper×2, "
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