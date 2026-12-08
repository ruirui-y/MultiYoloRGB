r"""S8 第 5 轮消融开关的单元自检（test_s8_modes.py）。

要证明三件事，才允许开训：

  ① full 模式逐位不变 —— 拿 git 里第 4 轮提交 fa2cde1 的 s8_dh_ca.py 当基准，
     同权重同输入跑一遍，输出与梯度必须用 torch.equal 完全相同。
  ② id 模式真的把调制关掉了 —— 前向就是 base 的输出 × 1.0（逐位），
     且注意力那几个卷积拿不到梯度。
  ③ nogen 模式真的把生成深度挡住了 —— 先验第 2 路恒 0，第 1/3 路正常非零；
     并且三种模式下 Stem 的输出逐位相同（第 0 层不受模式影响 = 无污染）。
  ④ 三种模式的参数量与 state_dict 键完全一致（消融是公平对照）。
  ⑤ 默认不传 --mode 时，train_s8.py 用的是 full。

用法：
    .venv\Scripts\python.exe test_s8_modes.py
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent
REF_COMMIT = "fa2cde1"          # 第 4 轮提交（S8 full 的原点）
REF_TMP = REPO / "_s8_full_ref_fa2cde1.py"

RESULTS = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}", flush=True)
    RESULTS.append(bool(ok))


def load_ref_module():
    """把第 4 轮的 s8_dh_ca.py 取出来当逐位基准。"""
    blob = subprocess.run(
        ["git", "-C", str(REPO), "show", f"{REF_COMMIT}:s8_dh_ca.py"],
        capture_output=True, check=True,
    ).stdout
    REF_TMP.write_bytes(blob)
    spec = importlib.util.spec_from_file_location("s8_dh_ca_ref", REF_TMP)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["s8_dh_ca_ref"] = mod
    spec.loader.exec_module(mod)
    return mod


def build_pair(mod, mode, module_is_ref=False):
    """构造一对 (stem, wrapper)。旧模块没有 mode 参数。"""
    stem_conv = nn.Conv2d(4, 8, 3, padding=1)
    base_conv = nn.Conv2d(8, 8, 3, padding=1)
    if module_is_ref:
        stem = mod.CleanStemCacheWrapper(stem_conv)
        wrapper = mod.DepthHoleCoordAttnWrapper(base_conv, stem, 8, reduction=8)
    else:
        stem = mod.CleanStemCacheWrapper(stem_conv, mode=mode)
        wrapper = mod.DepthHoleCoordAttnWrapper(base_conv, stem, 8, reduction=8, mode=mode)
    return stem, wrapper


def main():
    torch.manual_seed(0)
    sys.stdout.reconfigure(encoding="utf-8")

    import s8_dh_ca as new

    print("=" * 62)
    print(f"S8 消融开关自检   基准提交 {REF_COMMIT}")
    print("=" * 62)

    ref = load_ref_module()

    # 造一条固定的 5 通道输入：第 4 路真实深度里埋一些 0 当洞
    x5 = torch.rand(2, 5, 32, 32) * 200.0
    x5[0, 3, :4, :4] = 0.0
    x5[1, 3, 10:14, 20:24] = 0.0
    hole_px = int((x5[:, 3:4] == 0).sum().item())

    stem_ref, wrap_ref = build_pair(ref, "full", module_is_ref=True)
    stem_new, wrap_new = build_pair(new, "full")
    # 同一套权重（state_dict 里没有 _stem_box / s8_mode 这类普通属性）
    stem_new.load_state_dict(stem_ref.state_dict())
    wrap_new.load_state_dict(wrap_ref.state_dict())

    h_ref = stem_ref(x5)
    out_ref = wrap_ref(h_ref)
    h_new = stem_new(x5)
    out_new = wrap_new(h_new)

    # ---------- ① full 逐位不变 ----------
    same_out = torch.equal(out_ref, out_new)
    check("① full 前向逐位相同", same_out,
          f"max|Δ|={float((out_ref - out_new).abs().max().detach()):.3e}")

    out_ref.sum().backward()
    g_ref = wrap_ref.conv_shared[0].weight.grad.detach().clone()
    for p in wrap_new.parameters():
        p.grad = None
    out_new.sum().backward()
    g_new = wrap_new.conv_shared[0].weight.grad.detach().clone()
    same_grad = torch.equal(g_ref, g_new)
    check("① full 反向梯度逐位相同", same_grad,
          f"conv_shared.grad max|Δ|={float((g_ref - g_new).abs().max().detach()):.3e}")

    # ---------- ② id 模式真的关掉了调制 ----------
    stem_id, wrap_id = build_pair(new, "id")
    stem_id.load_state_dict(stem_ref.state_dict())
    wrap_id.load_state_dict(wrap_ref.state_dict())
    h_id = stem_id(x5)
    out_id = wrap_id(h_id)
    base_id = wrap_id.base(h_id)
    check("② id 前向 == base × 1.0（逐位）", torch.equal(out_id, base_id),
          f"max|Δ|={float((out_id - base_id).abs().max().detach()):.3e}")
    out_id.sum().backward()
    attn_params = [wrap_id.conv_shared[0].weight, wrap_id.conv_h.weight,
                   wrap_id.conv_w.weight, wrap_id.alpha]
    grads_none = all(p.grad is None for p in attn_params)
    check("② id 模式注意力参数无梯度", grads_none,
          "grads=" + str([None if p.grad is None else "有" for p in attn_params]))

    # ---------- ③ nogen 模式真的挡住了生成深度 ----------
    stem_ng, _ = build_pair(new, "nogen")
    stem_ng.load_state_dict(stem_ref.state_dict())
    h_ng = stem_ng(x5)
    prior = stem_ng._depth_prior
    c1_zero = float(prior[:, 1].abs().max()) == 0.0
    c0_ok = float(prior[:, 0].abs().sum()) > 0.0
    c2_ok = float(prior[:, 2].sum()) > 0.0
    hole_ok = 0 < int(prior[:, 2].sum().item()) < prior.shape[0] * prior.shape[2] * prior.shape[3]
    check("③ nogen 先验第 2 路（生成深度）恒 0", c1_zero,
          f"max|fused_d|={float(prior[:, 1].abs().max()):.3e}")
    check("③ nogen 先验第 1 路（真实深度）非零", c0_ok,
          f"sum={float(prior[:, 0].abs().sum()):.1f}")
    check("③ nogen 先验第 3 路（洞掩码）正常非全 0/全 1", c2_ok and hole_ok,
          f"洞掩码和={int(prior[:, 2].sum().item())}（输入里埋了 {hole_px} 个洞像素）")

    # 对照：full 模式的先验第 2 路应该等于输入第 5 路
    stem_full2, _ = build_pair(new, "full")
    stem_full2(x5)
    p_full = stem_full2._depth_prior
    check("③ 对照：full 先验第 2 路 == 输入第 5 路",
          torch.equal(p_full[:, 1], x5[:, 4]),
          f"max|Δ|={float((p_full[:, 1] - x5[:, 4]).abs().max()):.3e}")

    # Stem 不受模式影响（无污染）
    same_stem = torch.equal(h_ref, h_id) and torch.equal(h_ref, h_ng)
    check("③ 三种模式 Stem 输出逐位相同（第 0 层无污染）", same_stem,
          f"full vs id max|Δ|={float((h_ref - h_id).abs().max().detach()):.3e}, "
          f"full vs nogen max|Δ|={float((h_ref - h_ng).abs().max().detach()):.3e}")

    # ---------- ④ 三种模式参数结构与旧版一致 ----------
    from ultralytics import YOLO
    yolo = YOLO(str(REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt"), task="pose")
    base_params = sum(p.numel() for p in yolo.model.parameters())
    infos = {}
    keys = {}
    selfcheck = {}
    for mode in ("full", "id", "nogen"):
        y = YOLO(str(REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt"), task="pose")
        infos[mode] = new.apply_s8(y.model, mode=mode)
        keys[mode] = sorted(y.model.state_dict().keys())
        selfcheck[mode] = new.mode_selfcheck(y.model, mode=mode, verbose=False)
    added = {m: infos[m]["added_params"] for m in infos}
    check("④ 三种模式新增参数一致（6,944）",
          len(set(added.values())) == 1 and list(added.values())[0] == 6944,
          f"added={added}（基准 {base_params:,}）")
    check("④ 三种模式 state_dict 键完全一致",
          keys["full"] == keys["id"] == keys["nogen"],
          f"键数 {len(keys['full'])}")
    check("④ full 是默认模式", new.apply_s8(YOLO(str(REPO / "yolo26_4ch" /
          "yolo26n-pose_4ch.pt"), task="pose").model)["mode"] == "full", "apply_s8() 不传 mode")
    check("⑥ mode_selfcheck 三种模式都通过", all(selfcheck.values()),
          f"{selfcheck}（这是训练脚本开跑前会自己跑的那 1 秒自检）")

    # ---------- ⑦ 模式必须能随 checkpoint 存下来 ----------
    # ultralytics 保存的是 pickle 后的模型对象，s8_mode 是普通实例属性 → 会被一起存。
    # 若存不下来，评测时 id/nogen 权重会被当 full 加载，整个消融就废了。
    tmp_ckpt = REPO / "_s8_mode_pickle_tmp.pt"
    y_id = YOLO(str(REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt"), task="pose")
    new.apply_s8(y_id.model, mode="id")
    torch.save(y_id.model, tmp_ckpt)
    reloaded = torch.load(tmp_ckpt, weights_only=False)
    ok_mode = (getattr(reloaded.model[0], "s8_mode", None) == "id"
               and getattr(reloaded.model[16], "s8_mode", None) == "id"
               and getattr(reloaded.model[19], "s8_mode", None) == "id")
    check("⑦ 模式随 checkpoint 存取（id 不回退成 full）", ok_mode,
          f"stem={getattr(reloaded.model[0], 's8_mode', None)} "
          f"l16={getattr(reloaded.model[16], 's8_mode', None)} "
          f"l19={getattr(reloaded.model[19], 's8_mode', None)}")
    same_stem_ref = reloaded.model[16]._stem_box[0] is reloaded.model[0]
    check("⑦ 重新加载后 _stem_box 仍指向同一个 stem", same_stem_ref,
          f"l16._stem_box[0] is model[0] = {same_stem_ref}")
    tmp_ckpt.unlink(missing_ok=True)

    # ---------- ⑤ train_s8.py 默认 full ----------
    saved = sys.argv
    sys.argv = ["train_s8.py", "--data", "d.yaml", "--weights", "w.pt", "--name", "n"]
    try:
        import train_s8
        args = train_s8.parse_args()
        check("⑤ train_s8.py 默认 --mode full", args.mode == "full", f"mode={args.mode}")
    finally:
        sys.argv = saved

    REF_TMP.unlink(missing_ok=True)
    print("=" * 62)
    print(f"自检结果: {sum(RESULTS)}/{len(RESULTS)} PASS")
    print("=" * 62)
    sys.exit(0 if all(RESULTS) else 1)


if __name__ == "__main__":
    main()
