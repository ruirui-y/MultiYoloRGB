r"""第 12 轮：手心（palm）5 通道 DH-CA（S8）训练入口。

与手背 train_s8_generic.py 的唯一区别：5 通道在线拼图用 palm_s8.palm_load_image
（读 palm_dataset 的实采深度 + palm_dataset_gen 的生成深度），其余超参与 E120 逐项一致。

用法：
    python train_palm_s8.py --data <palm rgbd yaml> --name palm_S8_full_s0 --seed 0 --mode full
    python train_palm_s8.py --data <palm rgbd yaml> --name palm_S8_nogen_s0 --seed 0 --mode nogen
"""

import argparse
import sys

from ultralytics import YOLO

sys.stdout.reconfigure(encoding="utf-8")

import palm_s8  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="手心 5 通道 DH-CA（S8）训练")
    p.add_argument("--data", required=True, help="手心的 rgbd data yaml")
    p.add_argument("--weights", default=None,
                   help="4 通道起点权重；默认用手心这一代统一起点 yolo26_4ch/yolo26n-pose_4ch.pt")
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
    p.add_argument("--alpha-init", type=float, default=0.1, help="第 4~6 轮口径 = 0.1")
    p.add_argument("--gate-amp", type=float, default=0.25, help="门控幅度上限（scale ∈ 1±gate-amp）")
    return p.parse_args()


def main():
    args = parse_args()
    weights = args.weights or str(palm_s8.REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt")

    print("=" * 62)
    print(f"手心 DH-CA  实验名 {args.name}  种子 {args.seed}  卡 {args.device}  模式 {args.mode}")
    print(f"数据   {args.data}")
    print(f"起点   {weights}")
    print(f"门控   alpha_init={args.alpha_init}  gate_amp={args.gate_amp}")
    print("=" * 62)

    model = YOLO(weights, task="pose")
    actual = model.model.model[0].conv.weight.shape[1]
    print(f"起点卷积输入通道: {actual}（DH-CA 外部吃 5 通道，Stem 内部只吃 4 通道）")
    assert actual == 4, f"起点必须是 4 通道权重，实际 {actual}"

    trainer = palm_s8.make_palm_trainer(
        reduction=args.reduction, mode=args.mode,
        alpha_init=args.alpha_init, amp=args.gate_amp,
    )
    print(f"结构手术: palm_s8（动态解析 P3/P4 + CleanStemCacheWrapper + "
          f"DepthHoleCoordAttnWrapper×2, reduction={args.reduction}, mode={args.mode}）")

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
