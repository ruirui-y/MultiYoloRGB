r"""第 6 轮门控幅度消融（S8-open）的开跑前自检。

三件事，全在 CPU 上、十几秒内跑完：

    ① full 路径逐位不变：把加入 open 之前的 s8_dh_ca.py（提交 042e86b）取出来当基准，
       同权重、同输入下比较第 0 层输出/先验、层 16 的 _attention 输出，必须逐位相同。
    ② open 模式：参数量仍 +6,944、state_dict 键与 full 完全一致、
       s8_amp=1.0、alpha 初值 0.25。
    ③ 四种模式（full/id/nogen/open）的 1 秒自检都要通过；
       open 的初始 scale 展开必须明显宽于 full 的 ±2.5%。

用法：./.venv/Scripts/python.exe -X utf8 test_s8_open.py
"""

import importlib.util
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
WEIGHTS = REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt"
BASE_COMMIT = "042e86b"          # 加 open 之前的版本，full 路径的逐位基准

import s8_dh_ca as s8  # noqa: E402

from ultralytics import YOLO  # noqa: E402


def load_reference_module():
    """从 git 取出第 4 轮的 s8_dh_ca.py，当旧实现的基准。"""
    src = subprocess.check_output(
        ["git", "-C", str(REPO), "show", f"{BASE_COMMIT}:s8_dh_ca.py"],
        text=True, encoding="utf-8",
    )
    tmp = Path(tempfile.gettempdir()) / f"_s8_full_ref_{BASE_COMMIT}.py"
    tmp.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("_s8_full_ref", tmp)
    module = importlib.util.module_from_spec(spec)
    sys.modules["_s8_full_ref"] = module
    spec.loader.exec_module(module)
    return module


def build(mode, module):
    """同一份起点权重挂一次 S8，返回 (模型, 挂载信息)。"""
    model = YOLO(str(WEIGHTS), task="pose")
    info = module.apply_s8(model.model, mode=mode)
    return model, info


def main():
    results = []
    ref = load_reference_module()

    new_model, new_info = build("full", s8)
    old_model, old_info = build("full", ref)
    # 两个模型来自同一份 .pt，但注意力那几个卷积是随机初始化 → 把新模型参数灌进旧模型
    old_model.model.load_state_dict(new_model.model.state_dict())

    x = torch.randn(1, 5, 64, 64)
    with torch.no_grad():
        out_new = new_model.model.model[0](x)
        prior_new = new_model.model.model[0]._depth_prior
        out_old = old_model.model.model[0](x)
        prior_old = old_model.model.model[0]._depth_prior
    d_stem = float((out_new - out_old).abs().max())
    d_prior = float((prior_new - prior_old).abs().max())
    results.append(("① 第 0 层输出逐位相同", d_stem == 0.0, f"max|Δ|={d_stem:.3e}"))
    results.append(("① 三通道先验逐位相同", d_prior == 0.0, f"max|Δ|={d_prior:.3e}"))

    feats = torch.randn(1, new_info["attached"][0]["feat_ch"], 16, 16)
    with torch.no_grad():
        _, _, s_new = new_model.model.model[16]._attention(feats, prior_new)
        _, _, s_old = old_model.model.model[16]._attention(feats, prior_old)
    d_scale = float((s_new - s_old).abs().max())
    results.append(("① 层 16 的 scale 逐位相同", d_scale == 0.0, f"max|Δ|={d_scale:.3e}"))

    open_model, open_info = build("open", s8)
    keys_full = set(new_model.model.state_dict().keys())
    keys_open = set(open_model.model.state_dict().keys())
    results.append(("② open 新增参数 = 6,944", open_info["added_params"] == 6_944,
                    f"added={open_info['added_params']:,}（基准 {open_info['before_params']:,}）"))
    results.append(("② open 与 full 的 state_dict 键一致", keys_full == keys_open,
                    f"键数 {len(keys_open)}"))
    l16 = open_model.model.model[16]
    l19 = open_model.model.model[19]
    amp_ok = float(l16.s8_amp) == 1.0 and float(l19.s8_amp) == 1.0
    results.append(("② open 的幅度 s8_amp = 1.0", amp_ok, f"l16={l16.s8_amp} l19={l19.s8_amp}"))
    a16 = float(l16.alpha.detach().mean())
    a19 = float(l19.alpha.detach().mean())
    results.append(("② open 的 alpha 初值 = 0.25", abs(a16 - 0.25) < 1e-6 and abs(a19 - 0.25) < 1e-6,
                    f"l16={a16:.4f} l19={a19:.4f}"))

    with torch.no_grad():
        _, _, scale_open = l16._attention(feats, prior_new)
    spread_open = max(abs(float(scale_open.min()) - 1.0), abs(float(scale_open.max()) - 1.0))
    with torch.no_grad():
        _, _, scale_full = new_model.model.model[16]._attention(feats, prior_new)
    spread_full = max(abs(float(scale_full.min()) - 1.0), abs(float(scale_full.max()) - 1.0))
    results.append(("③ open 初始 scale 明显宽于 full", spread_open > 3 * spread_full,
                    f"open ±{spread_open * 100:.1f}% vs full ±{spread_full * 100:.1f}%"))

    for mode in ("full", "id", "nogen", "open"):
        try:
            model, _ = build(mode, s8)
            s8.mode_selfcheck(model.model, mode, verbose=False)
            results.append((f"③ mode_selfcheck({mode})", True, "通过"))
        except AssertionError as exc:                                    # noqa: PERF203
            results.append((f"③ mode_selfcheck({mode})", False, str(exc)))

    print("=" * 70)
    ok = 0
    for name, passed, detail in results:
        print(f"[{'PASS' if passed else 'FAIL'}] {name}: {detail}")
        ok += int(passed)
    print("=" * 70)
    print(f"自检结果: {ok}/{len(results)} PASS")
    return 0 if ok == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
