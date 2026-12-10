r"""第 11 轮单元自检：Geo-Topology Loss 的数学性质（GPU 训练前必须全过）。

跑法（不训练、不吃显存，秒级）：
    ./.venv/Scripts/python.exe test_r11_geoloss.py

三项检验：
    ① 完美预测：pred == gt 时 L_len = 0、L_dir = 0（误差 < 1e-6）
    ② 平移 / 等比缩放鲁棒：整体平移、整体放大 2 倍，L_geo 不变；
       单点 K0 或 K2 漂移 20px 时 L_geo 明显上升、梯度非零、无 NaN/Inf
    ③ 掩码语义：端点不可见的边不参与；全不可见时返回 0 且不产生 NaN

几何量级校准（真实 train batch 上的比例）在 calib_r11_geo.py，两者都过才允许开训。
"""

import sys

import torch

sys.stdout.reconfigure(encoding="utf-8")

from r11_geo_loss import EDGES, GeoTopologyLoss  # noqa: E402

STRIDE = 8.0          # P3 的 stride：1 栅格 = 8 像素
PX = 1.0 / STRIDE     # 1 像素 = 0.125 栅格
SCALE_PX = 100.0      # 假想手的 bbox 对角线尺度：100 像素

results = []


def check(name, ok, detail=""):
    results.append((name, bool(ok), detail))
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f": {detail}" if detail else ""), flush=True)


def fake_hand(n=2, dtype=torch.float64):
    """造一张"手"：7 个点，姿态接近真实手背（栅格单位，1 栅格 = 8 像素）。"""
    pts_px = torch.tensor([
        [420.0, 300.0],   # K0 虎口
        [300.0, 120.0],   # K1 食指指尖
        [380.0, 260.0],   # K2 食指根
        [520.0, 380.0],   # K3 手臂侧
        [430.0, 270.0],   # K4 无名指根
        [480.0, 300.0],   # K5 小指根
        [520.0, 330.0],   # K6 无名指侧
    ], dtype=dtype)
    gt = (pts_px / STRIDE).unsqueeze(0).repeat(n, 1, 1).contiguous()
    mask = torch.ones(n, 7, dtype=torch.bool)
    scale = torch.full((n, 1), SCALE_PX / STRIDE, dtype=dtype)
    stride = torch.full((n, 1), STRIDE, dtype=dtype)
    return gt, mask, scale, stride


def main():
    crit = GeoTopologyLoss()

    # ---------- ① 完美预测 ----------
    gt, mask, scale, stride = fake_hand()
    pred = gt.clone().requires_grad_(True)
    l_len, l_dir = crit(pred, gt, mask, scale, stride)
    check("① 完美预测 L_len≈0", float(l_len.detach()) < 1e-6, f"L_len={float(l_len.detach()):.3e}")
    check("① 完美预测 L_dir≈0", float(l_dir.detach()) < 1e-6, f"L_dir={float(l_dir.detach()):.3e}")

    # ---------- ② 平移不变 ----------
    shift = torch.tensor([37.0, -21.0], dtype=gt.dtype) / STRIDE
    p2 = (gt + shift).clone().requires_grad_(True)
    g2 = gt + shift
    l_len2, l_dir2 = crit(p2, g2, mask, scale, stride)
    check("② 整体平移后 L_len 不变",
          abs(float(l_len2.detach()) - float(l_len.detach())) < 1e-9,
          f"Δ={abs(float(l_len2.detach()) - float(l_len.detach())):.3e}")
    check("② 整体平移后 L_dir 不变",
          abs(float(l_dir2.detach()) - float(l_dir.detach())) < 1e-9,
          f"Δ={abs(float(l_dir2.detach()) - float(l_dir.detach())):.3e}")

    # ---------- ② 等比缩放不变（坐标与尺度同时 ×2）----------
    p3 = (gt * 2.0).clone().requires_grad_(True)
    g3 = gt * 2.0
    l_len3, l_dir3 = crit(p3, g3, mask, scale * 2.0, stride)
    check("② 整体放大 2 倍后 L_len 不变",
          abs(float(l_len3.detach()) - float(l_len.detach())) < 1e-9,
          f"L_len={float(l_len3.detach()):.3e}")
    check("② 整体放大 2 倍后 L_dir 不变",
          abs(float(l_dir3.detach()) - float(l_dir.detach())) < 1e-9,
          f"L_dir={float(l_dir3.detach()):.3e}")

    # 交叉项：预测放大、真值不动 → 应当被认为"骨长比例不对"，值明显变大
    p4 = (gt * 2.0).clone().requires_grad_(True)
    l_len4, _ = crit(p4, gt, mask, scale, stride)
    check("② 预测放大/真值不动 → L_len 明显>0", float(l_len4.detach()) > 0.1,
          f"L_len={float(l_len4.detach()):.4f}")

    # ---------- ② 单点漂移 20px：值上升 + 梯度非零有限 ----------
    # 注意量级：8 条边取平均，20px 漂移（手尺度 100px）只动到 2~4 条边，
    # Huber(beta=1) 在相对误差 <1 时是二次的，所以 L_geo 在 1e-3 量级属正常，
    # 真正要看的是"随漂移量单调上升"+"梯度非零"+"梯度只落在相连边上"。
    for kpt_name, idx in (("K0 虎口", 0), ("K2 食指根", 2)):
        geos = []
        for px in (20.0, 40.0):
            pk = gt.clone()
            pk[:, idx, 0] += px * PX          # 往右漂 px 像素
            pk = pk.clone().requires_grad_(True)
            l_len_k, l_dir_k = crit(pk, gt, mask, scale, stride)
            geo = l_len_k + 0.5 * l_dir_k
            geo.backward()
            g = pk.grad
            geos.append(float(geo.detach()))
            finite = bool(torch.isfinite(g).all())
            nz = bool((g.abs() > 1e-9).any())
            check(f"② {kpt_name} 漂移 {px:.0f}px → L_geo 上升", float(geo.detach()) > 1e-3,
                  f"L_geo={float(geo.detach()):.5f}")
            check(f"② {kpt_name} 漂移 {px:.0f}px → 梯度非零且有限", finite and nz,
                  f"grad_absmax={float(g.abs().max()):.3e} finite={finite} nonzero={nz}")
            # 只应该动到与该点相连的边（K0 连 0-2、0-3；K2 连 0-2、2-1、2-4、2-3）
            # 别的点上的梯度是浮点噪声（实测 <1e-8），用 1e-6 当门限
            touched = sorted({e for e in EDGES if idx in e})
            want = torch.zeros_like(g)
            for i, j in touched:
                want[:, i] = 1.0
                want[:, j] = 1.0
            outside = float((g.abs() * (1 - want)).max())
            check(f"② {kpt_name} 漂移 {px:.0f}px 的梯度只落在相连边上", outside < 1e-6,
                  f"相连边={touched} 相连边之外的梯度上界={outside:.3e}")
        check(f"② {kpt_name} 漂移越大 L_geo 越大（20px→40px）", geos[1] > geos[0],
              f"{geos[0]:.5f} → {geos[1]:.5f}")

    # ---------- ③ 掩码语义 ----------
    mask2 = mask.clone()
    mask2[:, 0] = False                      # K0 不可见 → (0,2)、(0,3) 两条边该被跳过
    l_len5, l_dir5 = crit(gt.clone(), gt.clone(), mask2, scale, stride)
    check("③ 端点不可见的边被跳过（值仍为 0）",
          abs(float(l_len5)) < 1e-9 and abs(float(l_dir5)) < 1e-9)

    mask3 = torch.zeros_like(mask)
    l_len6, l_dir6 = crit(gt.clone(), gt.clone(), mask3, scale, stride)
    check("③ 全部不可见 → 返回 0 且非 NaN",
          float(l_len6) == 0.0 and float(l_dir6) == 0.0
          and torch.isfinite(l_len6) and torch.isfinite(l_dir6))

    # ---------- ③ 空正样本 ----------
    empty = torch.zeros(0, 7, 2, dtype=gt.dtype, requires_grad=True)
    l_len7, l_dir7 = crit(empty, torch.zeros(0, 7, 2, dtype=gt.dtype),
                          torch.zeros(0, 7, dtype=torch.bool),
                          torch.zeros(0, 1, dtype=gt.dtype), torch.zeros(0, 1, dtype=gt.dtype))
    check("③ 0 个正样本 → 返回 0 且非 NaN",
          float(l_len7.detach()) == 0.0 and float(l_dir7.detach()) == 0.0)

    # ---------- ④ 数值尺度与 float32 一致性（训练实际用 float32）----------
    gt32, mask32, scale32, stride32 = fake_hand(dtype=torch.float32)
    p32 = (gt32 + 0.3).clone().requires_grad_(True)
    l_len32, l_dir32 = crit(p32, gt32, mask32, scale32, stride32)
    check("④ float32 下数值有限", bool(torch.isfinite(l_len32) and torch.isfinite(l_dir32)),
          f"L_len={float(l_len32):.5f} L_dir={float(l_dir32):.5f}")

    n_pass = sum(1 for _, ok, _ in results if ok)
    print(f"\n自检结果: {n_pass}/{len(results)} PASS")
    if n_pass != len(results):
        for name, ok, detail in results:
            if not ok:
                print(f"  未通过: {name} {detail}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
