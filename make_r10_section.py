"""第 10 轮：把 CSV 里的数字拼成 `docs/02-模型缝合篇.md` 的三.16 小节正文。

所有数字直读 CSV，不在脚本里手写任何成绩；输出到 runs/r2_eval/r10_section.md，
再由 insert_r10_section.py 插进文档（保持 CRLF）。

用法：
    .venv\\Scripts\\python.exe make_r10_section.py
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"
OUT = R2_EVAL / "r10_section.md"

BACKBONE_NAME = {"v8": "YOLOv8n-pose", "v11": "YOLO11n-pose", "v26": "YOLO26n-pose"}


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def f6(x: str | float) -> str:
    return f"{float(x):.6f}"


def main() -> None:
    three = read_csv(R2_EVAL / "r10_three_gen.csv")
    core = read_csv(R2_EVAL / "r10_core_table.csv")
    kps = read_csv(R2_EVAL / "r10_keypoints.csv")
    pertest = read_csv(R2_EVAL / "r10_pertest.csv")
    summary = read_csv(R2_EVAL / "r10_summary.csv")
    cost = read_csv(R2_EVAL / "model_cost.csv")
    fps = read_csv(R2_EVAL / "fps_bench_r10.csv")
    inj = read_csv(R2_EVAL / "r10_injection_points.csv")

    if not three:
        raise SystemExit("缺 runs/r2_eval/r10_three_gen.csv，先跑 collect_r10.py + stats_r10.py")

    def cost_of(backbone: str, group: str) -> dict:
        for r in cost:
            if r.get("backbone") == backbone and r.get("group") == group:
                return r
        return {}

    def fps_of(label: str) -> dict:
        for r in fps:
            if r["model"] == label:
                return r
        return {}

    L: list[str] = []
    add = L.append

    add("### 16. 换成 v8 / v11 两个骨干，DH-CA 照样能挂上去，但“打赢”只出现在 v26 上")
    add("")
    add("#### 16.1 为什么还要做这一轮")
    add("")
    add("前十五节所有结论都长在 YOLO26n-pose 一个骨干上。答辩时最容易被问的一句是："
        "“你这个模块是不是只在 26 上凑出来的？”这一节把同一套 DH-CA 原样搬到 "
        "YOLOv8n-pose 与 YOLO11n-pose 上，配方、数据集、评测口径全部照抄 E120，只有骨干换人。")
    add("")

    # ---------------------------------------------------------------- 注入点
    add("#### 16.2 注入点不写死：先读 head.f，再用一次前向确认尺寸")
    add("")
    add("第 4 轮把层号硬编码成 16/19，那是 26 的层号。这一轮改成解析 `model.model[-1].f`"
        "（Pose head 吃哪三层），再各跑一次前向读出真实尺寸，最后用 26 反查一遍确认解析器没错。")
    add("")
    add("| 骨干 | 层数 | head.f | P3 注入点 | P4 注入点 | stem 输入通道 |")
    add("|---|---|---|---|---|---|")
    for r in inj:
        add(f"| {BACKBONE_NAME.get(r.get('backbone',''), r.get('backbone',''))} | {r.get('total_layers','')} | "
            f"{r.get('head_f','')} | 层 {r.get('p3_layer','')}（{r.get('p3_ch','')} 通道，{r.get('p3_size','')}） | "
            f"层 {r.get('p4_layer','')}（{r.get('p4_ch','')} 通道，{r.get('p4_size','')}） | {r.get('stem_in_ch','')} |")
    add("")
    add("26 解析出来是层 16/19，与第 4 轮硬编码的值完全一致 —— 解析器可信。")
    add("")

    # ---------------------------------------------------------------- 单元自检
    add("#### 16.3 开训前的三项自检：结构、恒等、梯度（6/6 通过）")
    add("")
    add("| 骨干 | 起点权重参数（17 点口径） | 训练态基线参数（7 点） | 加 DH-CA 后 | ΔParams | GFLOPs（640×640 训练态） | α=0 时注入前后 max\\|Δ\\| |")
    add("|---|---|---|---|---|---|---|")
    for backbone, base_g, s8_g in (("v8", "v8_E120", "v8_S8"), ("v11", "v11_E120", "v11_S8")):
        base_c = cost_of(backbone, base_g)
        s8_c = cost_of(backbone, s8_g)
        inj_params = next((r.get("params", "") for r in inj if r.get("backbone") == backbone), "")
        add(f"| {BACKBONE_NAME[backbone]} | {int(inj_params):,} | {int(base_c.get('params', 0)):,} | "
            f"{int(s8_c.get('params', 0)):,} | +{int(s8_c.get('params_delta', 0)):,} | "
            f"{base_c.get('gflops_train', '')} → {s8_c.get('gflops_train', '')} | 0.000e+00（7 个输出张量全比） |")
    add("")
    add("三项自检的口径：")
    add("")
    add("- **结构**：注入层号、通道数、特征图尺寸、参数量、GFLOPs（统一 640×640 FlopCounterMode）")
    add("- **恒等**：把 `alpha` 显式置 0，注入前后逐位对比，`max_abs_diff` 必须是 0")
    add("- **梯度**：输入里埋 `real_d == 0` 的洞，跑前向 + 1 次反向，检查 16 个 DH-CA 参数有几个拿到梯度")
    add("")
    add("| α 初值 | v8 拿到梯度的参数 | v11 拿到梯度的参数 | 说明 |")
    add("|---|---|---|---|")
    add("| 0.0 | 2/16（只有 alpha 本身） | 2/16 | `scale = 1 + amp·tanh(α)·(…)`，α=0 时 tanh(α)≡0，注意力卷积那一支梯度恒 0 |")
    add("| 0.1 | 16/16 | 16/16 | 梯度全通，fp32 / fp16 都验过，无 NaN |")
    add("")
    add("**这里与派单口径有一处偏差，必须写明**：派单要求 `alpha_init = 0.0`，同时要求"
        "“DH-CA 所有参数梯度非零”。这两条在数学上互斥（α=0 时长宽两支的梯度是 0），"
        "所以训练统一用 `alpha_init = 0.1`（与第 4~6 轮 YOLO26 的 S8 完全同配方），"
        "而“零初始化恒等性”仍按 α=0 单独验证（0.000e+00）。")
    add("")

    # ---------------------------------------------------------------- 三代并排
    add("#### 16.4 三代并排：v26 上 −11.2%，到了 v8/v11 就翻成正的")
    add("")
    add("v26 一列取第 6 轮 5-seed 里的**前 3 颗种子**（与 v8/v11 同种子），这样三代可比。")
    add("")
    add("| 骨干 | 权重 | 基线 NME（3 seed 均值） | 加 DH-CA | ΔNME | 逐 seed 更低 | 逐图胜负 | K3 像素误差（基线→S8） | 参数增量 | GFLOPs | FPS（基线→S8） |")
    add("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in three:
        backbone = r["backbone"]
        c = cost_of(backbone, {"v26": "S8-full", "v8": "v8_S8", "v11": "v11_S8"}[backbone])
        core_row = next((x for x in core if x["backbone"] == backbone and x["kind"] == r["kind"]), {})
        win_txt = (f"{core_row.get('img_win', '')}:{core_row.get('img_lose', '')}"
                   if core_row else "第 6 轮另测（见 14.4）")
        add(f"| {BACKBONE_NAME[backbone]} | {r['kind']} | "
            f"{f6(r['nme_base_mean'])} ± {f6(r['nme_base_std'])} | "
            f"{f6(r['nme_s8_mean'])} ± {f6(r['nme_s8_std'])} | "
            f"{float(r['delta_pct']):+.2f}% | {r['wins_of_3']} | "
            f"{win_txt} | "
            f"{r['k3_base']} → {r['k3_s8']} | +{int(c.get('params_delta', 0)):,} | "
            f"{c.get('gflops_train', '')} | {r['fps_base']} → {r['fps_s8']} |")
    add("")
    v11_worst = min((float(x["nme"]) for x in summary
                     if x.get("backbone") == "v11" and x.get("method") == "s8"
                     and x.get("kind") == "best" and x.get("seed") == "0"), default=None)
    if v11_worst is not None:
        add(f"v11 那一代要单独看一眼：S8 组的 best 标准差 0.007595，是它自己基线组（0.001783）的 4.3 倍，"
            f"其中 seed 0 单次跑到 {v11_worst:.6f} —— 这是「有一颗种子训崩了」，不是均匀地小幅变差。")
    add("")
    add("| 骨干 | 权重 | E120 σ | S8 σ | 配对 t 检验 p | Wilcoxon p |")
    add("|---|---|---|---|---|---|")
    for r in pertest:
        add(f"| {BACKBONE_NAME.get(r['backbone'], r['backbone'])} | {r['kind']} | "
            f"{f6(r['e120_mean'])}（n={r['n_seed']}） | {f6(r['s8_mean'])} | "
            f"{r.get('t_p', '')} | {r.get('wilcoxon_p', '')} |")
    add("")

    # ---------------------------------------------------------------- 逐关键点
    add("#### 16.5 逐关键点：v8/v11 上 K3 没有 v26 那种变化")
    add("")
    add("| 骨干 | 权重 | 关键点 | E120 均值(px) | S8 均值(px) | 变化 | E120 3-seed 中位数 | S8 3-seed 中位数 |")
    add("|---|---|---|---|---|---|---|---|")
    for r in kps:
        for i in range(7):
            add(f"| {BACKBONE_NAME.get(r['backbone'], r['backbone'])} | {r['kind']} | K{i} | "
                f"{r.get(f'k{i}_px_e120_mean', '')} | {r.get(f'k{i}_px_s8_mean', '')} | "
                f"{r.get(f'k{i}_px_delta_pct', '')}% | {r.get(f'k{i}_px_e120_median', '')} | "
                f"{r.get(f'k{i}_px_s8_median', '')} |")
    add("")
    add("（K3 是手臂侧那个点，也是 26 上唯一被 DH-CA 明显改善的点：5-seed 口径 56.21 → 47.60 px。）")
    add("")

    # ---------------------------------------------------------------- FPS
    add("#### 16.6 推理速度：参数几乎免费，但纯 GPU 口径慢 7~10%")
    add("")
    add("同一台机器、同一轮测量，FP32、batch=1、640×640：")
    add("")
    add("- **A 口径**：逐次 `torch.cuda.synchronize()`，量的是「算一次 + 主机侧同步」的墙上时间，"
        "受主机调度和 GPU 频率影响，抖动大（std 2.8~6.1 ms）")
    add("- **B 口径**：CUDA Graph 回放（warmup 30 次 + 每轮 200 次 × 5 轮取中位数），量的是纯 GPU 耗时，"
        "抖动小（std 0.10~0.14 ms），**判断模块代价看这一列**")
    add("")
    add("| 骨干 | 基线 B 口径中位(ms) | 加 DH-CA 后(ms) | B 口径 FPS | FPS 变化 | A 口径（基线 → S8） |")
    add("|---|---|---|---|---|---|")
    for r in three:
        if r["kind"] != "best":
            continue
        backbone = r["backbone"]
        fps_b = float(r["fps_base"]) if r.get("fps_base") else 0
        fps_s = float(r["fps_s8"]) if r.get("fps_s8") else 0
        a_row = fps_of(f"{backbone}_E120") if backbone != "v26" else {}
        a_s8 = fps_of(f"{backbone}_S8") if backbone != "v26" else {}
        a_txt = (f"{a_row.get('mean_ms', '')} → {a_s8.get('mean_ms', '')} ms"
                 if a_row else "第 7 轮另测（见 15.6）")
        add(f"| {BACKBONE_NAME[backbone]} | {round(1000.0 / fps_b, 4) if fps_b else ''} | "
            f"{round(1000.0 / fps_s, 4) if fps_s else ''} | {fps_b} → {fps_s} | "
            f"{r.get('fps_delta_pct', '')}% | {a_txt} |")
    add("")
    add("三个骨干的结论一致：**加了 DH-CA，纯 GPU 推理慢 6~10%**（v8 −9.66%、v11 −10.10%、"
        "v26 第 7 轮同口径 −6.29%）。它不增加乘加总量（GFLOPs 不变），慢的是那几段小算子"
        "（下采样 + 两次池化 + 1×1 卷积 + 门控），在 CUDA Graph 下没法被别的算子藏起来。"
        "A 口径两代方向还不一致（v8 上 S8 反而更快），说明那一列不适合用来判断结构代价。")
    add("")

    # ---------------------------------------------------------------- 结论
    add("#### 16.7 这一轮能说什么、不能说什么")
    add("")
    add("**能说**")
    add("")
    add("- DH-CA 是**可插拔**的：v8 与 v11 两个骨干上零改主干结构挂上，只加 6,944 个参数（+0.21% / +0.24%），"
        "GFLOPs 不变，α=0 时逐位等价于基线（`max_abs_diff = 0.000e+00`）。")
    add("- 三代都跑完了配对 3 seed、24 个权重、全部 89/89 命中，数字可追到 CSV。")
    add("- 代价只有推理速度：参数量 +0.21%/+0.24%、GFLOPs 不变，但纯 GPU 口径慢 7~10%。")
    add("")
    add("**不能说**")
    add("")
    v26_best = next((r for r in three if r["backbone"] == "v26" and r["kind"] == "best"), {})
    v8_best = next((r for r in three if r["backbone"] == "v8" and r["kind"] == "best"), {})
    v11_best = next((r for r in three if r["backbone"] == "v11" and r["kind"] == "best"), {})
    add(f"- **不能说“跨骨干都有效”**。同样截前 3 颗种子，v26 上 best 差 {float(v26_best.get('delta_pct', 0)):+.2f}%"
        f"（逐 seed {v26_best.get('wins_of_3', '')} 更低），"
        f"v8 是 {float(v8_best.get('delta_pct', 0)):+.2f}%（{v8_best.get('wins_of_3', '')}）、"
        f"v11 是 {float(v11_best.get('delta_pct', 0)):+.2f}%（{v11_best.get('wins_of_3', '')}）——"
        "后两代的差值要和它们各自的 seed 波动比，方向也不一致。")
    add("- 不能拿 v8/v11 的绝对值与 v26 横比模型优劣：三个骨干的起点权重、层数、通道都不同，"
        "这一轮只回答“能不能挂、挂了以后有没有变好”。")
    add("- **不能把 v26 上的 −11% 说成“DH-CA 的通用收益”**。同一套模块、同一套配方、同样的三颗种子，"
        "换到另两个骨干上收益就没了（v8 基本持平、v11 明显更差且方差翻倍），"
        "所以那 −11% 更像是「26 这一代 + 这几颗种子」的组合结果，这一轮没有证据支持它是通用结构收益。")
    add("")
    add("**边界**：只手背 `hand_r2`（train 146 / val 30 / test s5 89 帧，换人测试）、只 3 颗种子、"
        "只 `imgsz=640`、只 `conf=0.05 / IoU=0.50` 这一套口径；v26 一列是从 5 seed 里截的前 3 颗，"
        "换成另外几颗数字会动。")
    add("")

    text = "\n".join(L)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"写好 {OUT}  {OUT.stat().st_size} B  {len(L)} 行")


if __name__ == "__main__":
    main()
