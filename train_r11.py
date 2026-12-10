r"""第 11 轮：几何拓扑损失（Geo-Topology Loss）训练脚本 —— YOLO26n-pose。

网络结构与推理路径与第 4~6 轮完全一致（DH-CA 开关决定挂不挂），本轮只多一件事：
训练期把 λ_geo·(L_len + 0.5·L_dir) 加到总 Pose Loss 上，推理期零开销。

四组配置（由 --dhca / --geo-lambda 组合）：
    E120          --dhca off --geo-lambda 0        （第 6 轮基线，不重跑，只做对照）
    E120_Geo      --dhca off --geo-lambda <low>    （2×2 因子消融的另一半）
    S8_Geo_low    --dhca on  --geo-lambda <low>
    S8_Geo_high   --dhca on  --geo-lambda <high>

用法：
    python train_r11.py --name r11_s8geo_low_s0 --seed 0 --dhca on --geo-lambda 0.05
    python train_r11.py --name r11_e120geo_s0  --seed 0 --dhca off --geo-lambda 0.05
"""

import argparse
import sys

from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer

sys.stdout.reconfigure(encoding="utf-8")

import s8_generic  # noqa: E402
from r11_geo_loss import attach_geo_criterion  # noqa: E402

DEFAULT_WEIGHTS = "yolo26_4ch/yolo26n-pose_4ch.pt"


def parse_args():
    p = argparse.ArgumentParser(description="第 11 轮几何拓扑损失训练（26，手背 hand_r2）")
    p.add_argument("--data", required=True, help="数据配置 yaml 的绝对路径")
    p.add_argument("--weights", default=DEFAULT_WEIGHTS, help="4 通道起点权重")
    p.add_argument("--name", required=True, help="训练输出目录名")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dhca", default="on", choices=["on", "off"],
                   help="on = 挂 DH-CA（S8 结构），off = 原生 4 通道（E120 结构）")
    p.add_argument("--geo-lambda", type=float, default=0.0, help="几何损失权重 λ_geo")
    p.add_argument("--geo-dir-weight", type=float, default=0.5, help="方向项在几何损失里的系数")
    p.add_argument("--geo-len-delta", type=float, default=1.0, help="长度项 SmoothL1 的 beta")
    p.add_argument("--geo-min-edge-px", type=float, default=1.0,
                   help="方向项只算 GT 边长超过这个像素数的边")
    # 结构侧（与第 4~6 轮 S8 同口径）
    p.add_argument("--reduction", type=int, default=8)
    p.add_argument("--mode", default="full", choices=["full", "id", "nogen", "open"])
    p.add_argument("--alpha-init", type=float, default=0.1)
    p.add_argument("--gate-amp", type=float, default=0.25)
    # 训练口径（与 E120 逐项一致）
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--patience", type=int, default=120)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default="runs/train_r2")
    return p.parse_args()


def main():
    args = parse_args()
    use_dhca = args.dhca == "on"

    print("=" * 62)
    print(f"第 11 轮 Geo-Topology  实验名 {args.name}  种子 {args.seed}  卡 {args.device}")
    print(f"数据   {args.data}")
    print(f"起点   {args.weights}")
    print(f"结构   {'DH-CA(S8)' if use_dhca else '原生 4 通道(E120)'}"
          + (f"  mode={args.mode} alpha_init={args.alpha_init} amp={args.gate_amp}" if use_dhca else ""))
    print(f"几何   λ_geo={args.geo_lambda}  dir_weight={args.geo_dir_weight}"
          f"  len_delta={args.geo_len_delta}  min_edge_px={args.geo_min_edge_px}")
    print("=" * 62)

    model = YOLO(args.weights, task="pose")
    actual = model.model.model[0].conv.weight.shape[1]
    print(f"起点卷积输入通道: {actual}")
    assert actual == 4, f"起点必须是 4 通道权重，实际 {actual}"

    if use_dhca:
        Base = s8_generic.make_generic_trainer(
            reduction=args.reduction, mode=args.mode,
            alpha_init=args.alpha_init, amp=args.gate_amp,
        )
    else:
        Base = PoseTrainer

    class R11Trainer(Base):
        """几何损失只在训练期加：换掉 init_criterion，让 ultralytics 自己那一刻建。"""

        def get_model(self, cfg=None, weights=None, verbose=True):
            m = super().get_model(cfg=cfg, weights=weights, verbose=verbose)
            holder = attach_geo_criterion(
                m,
                lambda_geo=args.geo_lambda,
                dir_weight=args.geo_dir_weight,
                len_delta=args.geo_len_delta,
                min_edge_px=args.geo_min_edge_px,
            )
            m._r11_geo_holder = holder
            return m

        def final_eval(self):
            """收尾只做权重瘦身，不做自动验证。

            为什么跳过：5 通道（DH-CA）模型走 ultralytics 原版 validator 时，validator 会自己
            建 4 通道 dataloader，必崩 `weight of size [16, 5, 1, 1], expected input[1, 4, 160, 1]`
            （第 4 轮已知根因）。权重在训练过程中已经存好，评测统一走 eval_s8.py / test_all.py，
            与第 6 轮同口径。三种配置都跳过，保证处理方式一致。
            """
            from ultralytics.utils.torch_utils import strip_optimizer

            if self.last.exists():
                strip_optimizer(self.last)
            if self.best.exists():
                strip_optimizer(self.best)
            print("[r11] 收尾跳过 ultralytics 自动验证（5 通道走原版 validator 必崩），"
                  "best.pt / last.pt 已瘦身，评测走外部脚本", flush=True)

    trainer = R11Trainer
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
