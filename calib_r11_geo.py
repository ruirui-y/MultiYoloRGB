r"""第 11 轮：几何拓扑损失的量级校准（用 1 个真实 train batch，不训练）。

为什么必须先校准：λ_geo 不是拍脑袋定的。几何项和原 pose loss 量纲完全不同
（一个是相对骨长/角度的无量纲数，一个已经按 bbox 面积归一化过），
必须实测"这一项在真实数据上是 pose loss 的几倍"，才能定出让它占
5%~10%（温和档）和 20%~30%（较强档）的 λ。

跑法：
    ./.venv/Scripts/python.exe calib_r11_geo.py --dhca on      # 主口径（S8 结构）
    ./.venv/Scripts/python.exe calib_r11_geo.py --dhca off     # E120 结构（参考）

输出：原 loss 各分量、未乘系数的 L_len / L_dir、以及建议的两档 λ_geo。
"""

import argparse
import csv
import sys
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.loss import E2ELoss

sys.stdout.reconfigure(encoding="utf-8")

import s8_generic  # noqa: E402
from r11_geo_loss import GEO_CFG_ATTR, GeoPoseLoss26  # noqa: E402

LOW_TARGET = 0.075   # 温和档瞄准 pose_loss 的 7.5%（区间 5%~10% 的中点）
HIGH_MULT = 3.5      # 较强档 = 温和档 × 3.5（派单要求 3~4 倍 → 约 26%，落在 20%~30%）


def parse_args():
    p = argparse.ArgumentParser(description="几何拓扑损失量级校准（1 个真实 batch）")
    p.add_argument("--data", required=True)
    p.add_argument("--weights", default="yolo26_4ch/yolo26n-pose_4ch.pt")
    p.add_argument("--dhca", default="on", choices=["on", "off"])
    p.add_argument("--dir-weight", type=float, default=0.5)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--out", default="runs/r2_eval/r11_geo_calib.csv",
                   help="校准结果落盘（追加一行；文档里的校准数字要能指回这个文件）")
    return p.parse_args()


def main():
    args = parse_args()
    use_dhca = args.dhca == "on"

    from ultralytics.models.yolo.pose.train import PoseTrainer

    if use_dhca:
        Base = s8_generic.make_generic_trainer(reduction=8, mode="full", alpha_init=0.1, amp=0.25)
    else:
        Base = PoseTrainer

    class CalibTrainer(Base):
        pass

    overrides = dict(
        model=args.weights,
        data=args.data, imgsz=args.imgsz, batch=args.batch, device=args.device,
        workers=0, task="pose", epochs=1, project="runs/_calib", name="calib",
        # 与训练口径一致的增强设置：这样这一批就是"真实训练会看到的图"
        mosaic=0.0, mixup=0.0, copy_paste=0.0, fliplr=0.0, flipud=0.0,
        degrees=10.0, translate=0.1, scale=0.2, hsv_h=0.0, hsv_s=0.0, hsv_v=0.0,
        amp=False,
    )
    trainer = CalibTrainer(overrides=overrides)
    trainer.data = trainer.get_dataset()
    yolo = YOLO(args.weights, task="pose")
    # 注意：这一版 ultralytics 的 get_model(weights=...) 要的是"模型对象"不是路径
    # （ultralytics 自己在 Model.train() 里也是传 self.model），传字符串会报
    # AttributeError: 'str' object has no attribute 'float'
    model = trainer.get_model(cfg=yolo.model.yaml, weights=yolo.model, verbose=True)
    model = model.to(trainer.device)
    model.train()
    # build_dataset 里要读 unwrap_model(self.model).stride，所以必须先把模型挂回 trainer
    # （trainer.__init__ 里 self.model 只是个路径字符串）
    trainer.model = model
    # criterion 构造时要读 model.args（超参）和 model.stride（前向之后才有）
    model.args = trainer.args

    loader = trainer.get_dataloader(trainer.data["train"], batch_size=args.batch,
                                    rank=-1, mode="train")
    batch = next(iter(loader))
    batch = trainer.preprocess_batch(batch)
    print(f"\n真实 batch：img {tuple(batch['img'].shape)} dtype={batch['img'].dtype} "
          f"keypoints {tuple(batch['keypoints'].shape)} 目标数 {int(batch['batch_idx'].numel())}")

    with torch.no_grad():
        preds = model(batch["img"])
    print(f"前向输出类型：{type(preds).__name__}"
          + (f"，键 {sorted(preds.keys())}" if isinstance(preds, dict) else ""))

    # λ 探针：先用 1.0 跑一遍，读出来的 geo_loss 就是"未乘系数的原始量级"
    # 走 E2ELoss（与训练同一条路径）：created[0]=one2many、created[-1]=one2one；
    # trainer 日志里报的是 one2one 那一支，所以下面读它
    model.__dict__[GEO_CFG_ATTR] = {
        "lambda_geo": 1.0, "dir_weight": args.dir_weight,
        "len_delta": 1.0, "min_edge_px": 1.0,
    }
    crit = E2ELoss(model, GeoPoseLoss26)
    vec, items = crit(preds, batch)
    one2one = crit.one2one
    parts = one2one.last_parts or {}
    hyp = one2one.hyp

    pose = float(items["pose_loss"])
    kobj = float(items.get("kobj_loss", 0.0))
    l_len = float(parts.get("len", 0.0))
    l_dir = float(parts.get("dir", 0.0))
    geo = l_len + args.dir_weight * l_dir
    total = float(vec.detach().sum())

    print("\n" + "=" * 62)
    print("原 Pose Loss 各分量（已含各自 gain；one2one 分支 = 训练日志里的那几列）")
    for k, v in items.items():
        print(f"  {k:<22} {float(v):.6f}")
    print(f"  loss 向量合计（×batch_size 前）           {total / batch['img'].shape[0]:.6f}")
    print("\n几何项原始量级（未乘 λ）")
    print(f"  L_len（相对骨长 SmoothL1）               {l_len:.6f}")
    print(f"  L_dir（1-cos，系数 {args.dir_weight}）           {l_dir:.6f}")
    print(f"  L_geo = L_len + {args.dir_weight}·L_dir            {geo:.6f}")
    ratio = geo / pose if pose else float("inf")
    print(f"  L_geo / pose_loss                      {ratio:.4f}（1 单位 λ 会让几何项占 {ratio * 100:.2f}%）")

    if ratio > 0:
        lam_low = LOW_TARGET / ratio
        lam_high = lam_low * HIGH_MULT
        print("\n建议 λ_geo")
        print(f"  温和档 S8_Geo_low / E120_Geo：λ={lam_low:.6f}"
              f"  → 几何项/pose_loss ≈ {LOW_TARGET * 100:.1f}%"
              f"（λ×L_geo={lam_low * geo:.4f}）")
        print(f"  较强档 S8_Geo_high：        λ={lam_high:.6f}"
              f"  → 几何项/pose_loss ≈ {LOW_TARGET * HIGH_MULT * 100:.1f}%"
              f"（λ×L_geo={lam_high * geo:.4f}）")
    # 落盘成 CSV：文档里的校准数字必须能指回文件（verify_doc_numbers.py 只认真值池里的 CSV）
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "structure": "S8_5ch_dhca" if args.dhca == "on" else "E120_4ch",
        "dhca": args.dhca,
        "box_loss": round(float(items.get("box_loss", 0.0)), 6),
        "pose_loss": round(pose, 6),
        "kobj_loss": round(kobj, 6),
        "cls_loss": round(float(items.get("cls_loss", 0.0)), 6),
        "l1_loss": round(float(items.get("l1_loss", 0.0)), 6),
        "rle_loss": round(float(items.get("rle_loss", 0.0)), 6),
        "l_len": round(l_len, 6),
        "l_dir": round(l_dir, 6),
        "l_geo": round(geo, 6),
        "ratio_geo_over_pose": round(ratio, 6),
        "lambda_low": round(LOW_TARGET / ratio, 6) if ratio else "",
        "lambda_high": round(LOW_TARGET / ratio * HIGH_MULT, 6) if ratio else "",
        "batch": args.batch,
        "imgsz": args.imgsz,
    }
    write_header = not out.is_file()
    with out.open("a", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"\n已写入 {out}")
    print("=" * 62)


if __name__ == "__main__":
    main()
