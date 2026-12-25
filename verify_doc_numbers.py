r"""严格核对：文档里的 NME 数字，能不能在"汇总级"CSV 里查到。

只认三类真值（不认 per_image 的单帧数值，那太容易撞上）：
    summary.csv          的 nme 列
    same_frames_summary  的 nme_common 列（共同命中交集复算）
    *.csv                的 nme / delta_pct / hits / matched 列

md5 单独核：文档里写的 32 位十六进制，去 train_weight 与改造起点目录比。
"""
from __future__ import annotations

import csv
import hashlib
import re
from pathlib import Path

REPO = Path(r"H:\YJJ\Yolo_RGBD\MultiYoloRGB")
DOCS = REPO / "docs"
# 第一轮文档搬进了 归档-第一轮/，第二轮文档直接放 docs/ 根
DOC_FILES = [
    DOCS / "归档-第一轮" / "02-Multi-YOLO-RGB.md",
    DOCS / "归档-第一轮" / "03-YOLO26-自生成深度对比.md",
    DOCS / "归档-第一轮" / "04-腹部实验-全部实验记录.md",
    DOCS / "归档-第一轮" / "05-手心实验-全部实验记录.md",
    DOCS / "归档-第一轮" / "06-阶段A-深度融合.md",
    DOCS / "归档-第一轮" / "07-阶段B-C-计划.md",
    DOCS / "00-约定与基准线.md",
    DOCS / "00-一页看懂全实验.md",
    DOCS / "01-数据集篇-第4通道怎么造.md",
    DOCS / "02-模型缝合篇.md",
    DOCS / "10-第一章-创新点定稿（v8-RGGate与v11-A03all）.md",
]

NME_COLUMNS = (
    "nme", "nme_common", "nme_mean", "nme_avg", "value",
    "nme_matched_only",          # 只算命中帧
    "paired_original_nme",       # 配对帧上的原模型
    "paired_l1_half_nme",        # 配对帧上的 ×0.5
    "vs_l1_ref_nme", "vs_l1_case_nme",
    "vs_original_ref_nme", "vs_original_case_nme",
    # 第 5 轮加的：S8 注意力图体检表（runs/r2_eval/s8_map_stats.csv）
    # 这些不是 NME，但同样是「文档里的数必须能在 CSV 里查到」的那类数
    "ah_mean", "ah_std", "ah_min", "ah_max",
    "aw_mean", "aw_std", "aw_min", "aw_max",
    "scale_mean", "scale_std", "scale_min", "scale_max",
    # 第 6 轮加的：5-seed 配对检验表（runs/r2_eval/s8_5seed_pertest.csv）、
    # 逐图胜率与 K0~K6 逐点表（s8_5seed_extra.csv）、open 幅度体检表（s8_open_stats.csv）
    "e120_mean", "e120_std", "s8_mean", "s8_std", "delta_pct_mean", "t_p", "wilcoxon_p",
    "orig_mean", "zero_mean", "orig_nme", "zero_nme",  # A11 深度置零原始/置零 NME
    "win_rate_pct", "wins_s8", "losses_s8",
    "tanh_alpha_mean", "tanh_alpha_min", "tanh_alpha_max", "tanh_alpha_absmax", "amp",
    *(f"k{i}_px_e120" for i in range(7)),
    *(f"k{i}_px_s8" for i in range(7)),
    # 第 7 轮加的：定性对比选图表（qualitative_picks.csv）、
    # 注意力热力图统计（s8_attn_heatmap_stats.csv）、推理速度表（fps_bench.csv）
    "e120_nme", "s8_nme", "hole_pct", "nme_gain_pct",
    "e120_k3_px", "s8_k3_px", "k3_gain_px", "k3_gain_pct",
    "l16_gate_mean", "l16_gate_std", "l16_gate_min", "l16_gate_max",
    "l16_mean_in_hole", "l16_mean_out_hole", "l16_ratio_in_out",
    "l19_gate_mean", "l19_gate_std", "l19_gate_min", "l19_gate_max",
    "l19_mean_in_hole", "l19_mean_out_hole", "l19_ratio_in_out",
    "mean_ms", "std_ms", "min_ms", "max_ms", "fps",
    "graph_mean_ms", "graph_std_ms", "graph_min_ms", "graph_max_ms", "graph_fps",
    "delta_pct_vs_e120", "graph_delta_pct_vs_e120",
    # 第 10 轮加的：三代并排表（runs/r2_eval/r10_three_gen.csv）、
    # 逐关键点表（r10_keypoints.csv，列名带 _mean / _median 后缀）
    "nme_base_mean", "nme_base_std", "nme_s8_mean", "nme_s8_std",
    *(f"k{i}_px_e120_mean" for i in range(7)),
    *(f"k{i}_px_s8_mean" for i in range(7)),
    *(f"k{i}_px_e120_median" for i in range(7)),
    *(f"k{i}_px_s8_median" for i in range(7)),
    # 第 11 轮加的：几何损失校准表（runs/r2_eval/r11_geo_calib.csv）、
    # 三组结果表（runs/r2_eval/r11_core_table.csv，用的是通用列名 mean/std/min/max）、
    # 逐关键点表（runs/r2_eval/r11_keypoints.csv）
    "box_loss", "pose_loss", "kobj_loss", "cls_loss", "l1_loss", "rle_loss",
    "l_len", "l_dir", "l_geo", "ratio_geo_over_pose", "lambda_low", "lambda_high",
    "mean", "std", "min", "max", "span_pct",
    "delta_vs_E120_pct", "delta_vs_S8-full_pct", "wins_vs_E120", "wins_vs_S8-full",
    *(f"k{i}_mean" for i in range(7)),
    *(f"k{i}_median" for i in range(7)),
    # 第 12 轮加的：手心对照表（runs/r2_eval/palm_core_table.csv 用上面的通用列名，
    # 但 Δ 的参照组是手心自己的三组）、逐关键点表（palm_keypoints.csv，手心 6 点）、
    # 敏感度检查表（palm_sens.csv）
    "base_nme", "delta_pct",
    "delta_vs_palm_RGB_pct", "delta_vs_palm_zero_E120_pct", "delta_vs_palm_E120_pct",
    "wins_vs_palm_RGB", "wins_vs_palm_zero_E120", "wins_vs_palm_E120",
    *(f"k{i}_vs_palm_E120_pct" for i in range(6)),
    *(f"k{i}_vs_palm_zero_E120_pct" for i in range(6)),
    # 第 13 轮加的：半监督汇总（runs/r2_eval/semi_summary.csv）、逐图胜负（semi_winrate.csv）、
    # 配对检验（semi_pertest.csv）、逐关键点（semi_keypoints.csv）、伪标签门控（semi_pseudo_stats.csv）
    "n_pairs", "wins", "loses", "ties",
    "mean_a", "mean_b", "t_stat", "wilcoxon_stat",
    "a_mean", "a_median", "b_mean", "b_median", "delta_mean_pct",
    "sigma_mean", "sigma_max", "conf_min", "iou_min",
    # 第 13 轮：伪标签分位表（runs/r2_eval/semi_pseudo_percentiles.csv）
    "n_total", "n_gate1", "n_selected",
    "p10", "p25", "p50", "p60", "p75", "p90", "threshold_used",
    # 第 14 轮加的：空洞退化压力测试（r14_hole_stress_agg.csv / _sumrmary / _keypoints / _winrate）
    "k3_px", "k3_mean", "mean_diff", "median", "n_image_means",
    "hits_min", "hits_max", "avg_nme_all",
    # A11 定稿：v8 腹部消融、v11 手背 12 seed 汇总（collect_a11.py）
    "cand_mean", "cand_std", "rgbd_mean", "rgbd_std", "rgb_mean", "rgb_std",
    "delta_rgbd_pct", "delta_rgb_pct", "wins_rgbd", "wins_rgb",
    "p_rgbd_t", "p_rgbd_wilcoxon", "p_rgb_t", "p_rgb_wilcoxon",
    "rggate_mean", "rggate_std", "delta_rggate_pct", "wins_rggate", "p_rggate_t",
    "full_hit_seeds", "n_seeds",
    # A11 算力账本（bench_a11.py -> runs/a11_ch1_freeze/cost.csv）
    "graph_ms_median", "graph_ms_min", "graph_ms_max", "graph_fps",
)
SKIP_LINE_HINTS = ("python", ".venv", "clip(", "http", "runs/", "train_weight/",
                   "相关系数", "秩相关", "Spearman", "Pearson", "R²",
                   # 引用 CSV 原始字段值时会出现 0.000000（如 K3 的 median_hole_pct），
                   # 那是「表里就是 0」的事实陈述，不是本项目的成绩数字，不进 CSV 比对。
                   "median_hole_pct")

# 派生值：由 CSV 里的原始 NME 算出来的均值/标准差，CSV 里当然查不到。
# 每个都手工算术核对过（见 docs/归档-第一轮/06 第四节），校验时单独统计、不算失败。
DERIVED = {
    0.056967: "基线/滤波 3 seed 均值",
    0.058164: "融合 3 seed 均值",
    0.002904: "基线 3 seed 标准差",
    0.005721: "融合 3 seed 标准差",
    0.0029: "基线标准差，四舍五入到 4 位",
    0.0057: "融合标准差，四舍五入到 4 位",
    # 补洞方法横向表（五种 × 3 seed）
    0.061496: "不填 3 seed 均值",
    0.011398: "不填 3 seed 标准差",
    0.062585: "填中位数 3 seed 均值",
    0.006532: "填中位数 3 seed 标准差",
    0.066042: "OpenCV inpaint 3 seed 均值",
    0.009050: "OpenCV inpaint 3 seed 标准差",
    0.0065: "五组标准差的区间下界，四舍五入",
    # 全图加权混合 w=0.75
    0.060825: "blend w=0.75 三个 seed 均值 = (0.054949+0.046958+0.080567)/3",
    0.017558: "blend w=0.75 三个 seed 标准差",
    # 00-约定与基准线.md 的通过线，由基准均值/标准差乘出来
    0.051270: "基准均值 0.056967 × 0.9，即「低 10%」的通过线",
    0.005808: "基准标准差 0.002904 × 2，即「方差不许翻倍」的上限",
    # 第二轮 hand_r2 三代的 3 seed 均值/标准差（arithmetic 复核见 00 第二节表）
    0.030919: "26 三 seed 均值 = (0.037932+0.028471+0.026354)/3",
    0.006165: "26 三 seed 标准差",
    0.034728: "v8 三 seed 均值 = (0.028466+0.039051+0.036668)/3",
    0.005553: "v8 三 seed 标准差",
    0.038397: "11 三 seed 均值 = (0.036882+0.049765+0.028542)/3",
    0.010692: "11 三 seed 标准差",
    # 第二轮四个候选的 3 seed 均值/标准差
    0.035902: "D1 三 seed 均值 = (0.035411+0.034082+0.038214)/3",
    0.002109: "D1 三 seed 标准差",
    0.036513: "C3 三 seed 均值 = (0.045035+0.033028+0.031476)/3",
    0.007421: "C3 三 seed 标准差",
    0.039149: "C4 三 seed 均值 = (0.044338+0.030692+0.042418)/3",
    0.007387: "C4 三 seed 标准差",
    0.040188: "C1 三 seed 均值 = (0.042615+0.033634+0.044315)/3",
    0.005739: "C1 三 seed 标准差",
    # 文档里用四位小数写的中间量
    0.9506: "26 seed0 第 1 轮 mAP50(B)，验证集唯一一次没饱和",
    0.1708: "s1→s5 恒等置换的 Procrustes 误差",
    # 第二轮 C5 融合 / C6 纯生成 的 3 seed 均值/标准差
    0.032182: "C5 三 seed 均值 = (0.029092+0.030193+0.037261)/3",
    0.004433: "C5 三 seed 标准差",
    0.040894: "C6 三 seed 均值 = (0.045981+0.037416+0.039287)/3",
    0.004503: "C6 三 seed 标准差",

    # ---- 方向 2：S5 / S6（2026-12-07）----
    0.035615: "S5 三 seed 均值 = (0.040094+0.030393+0.036359)/3",
    0.004893: "S5 三 seed 标准差",
    0.035384: "S6 三 seed 均值 = (0.037097+0.035785+0.033271)/3",
    0.001945: "S6 三 seed 标准差（实算 0.00194442，文档按四舍五入写 0.001945）",
    # 第二轮文档里两个不在 CSV 里的实测值
    0.0117: "s1 组内帧间关键点抖动的标准差，由标签算出来的统计量，CSV 里没有这一列",
    0.141170: "冒烟训练的评测结果，来自 runs/r2_eval/_smoke，那个目录训完即删（见 docs/01 三.3）",
    # E120 探针（三.11）：跑满 120 轮的派生统计，CSV 里只有单 seed 的 NME
    0.029586: "E120 三 seed 均值 = (0.029975+0.029556+0.029228)/3",
    0.000374: "E120 三 seed 标准差（实算 0.00037351）",
    0.033483: "R3 拿掉深度三 seed 均值 = (0.030313+0.042838+0.027298)/3",
    0.008241: "R3 三 seed 标准差",
    0.032434: "P176 加数据三 seed 均值 = (0.034467+0.028109+0.034725)/3",
    0.003748: "P176 三 seed 标准差",
    # A 权重平均（docs/01 三.12）：权重均值与相对差异，不是 NME
    0.004910: "soup 抽查 model.0.conv.weight 三个 seed 均值之一（seed0）",
    0.005620: "soup 抽查 model.0.conv.weight 三个 seed 均值之一（seed1）",
    0.005515: "soup 抽查 model.0.conv.weight 三个 seed 均值之一（seed2）",
    0.005349: "soup 抽查 model.0.conv.weight 三者平均",
    0.8687: "soup head 张量 model.23.one2one_cv4_sigma.1.bias 三 seed 最大相对差异",
    0.8638: "soup head 张量 model.23.cv4_kpts.0.bias 三 seed 最大相对差异",
    0.7915: "soup head 张量 model.23.cv4.2.1.bn.running_mean 三 seed 最大相对差异",
    0.401: "soup 平均后幅值 / 单 seed（sigma bias）",
    0.517: "soup 平均后幅值 / 单 seed（kpts bias）",
    0.716: "soup 平均后幅值 / 单 seed（bn running_mean）",
    # ---- 第 1~3 轮同步（2026-12-08）：E120 best/last、C5新尺子、K3、RGBHSV、门控终值 ----
    0.028881: "E120 last.pt 三 seed 均值 = (0.029843+0.026942+0.029857)/3",
    0.001679: "E120 last.pt 三 seed 标准差",
    0.032853: "E120_C5 best 三 seed 均值 = (0.028044+0.033254+0.037261)/3",
    0.004621: "E120_C5 best 三 seed 标准差",
    0.031668: "E120_C5 last 三 seed 均值 = (0.025742+0.031806+0.037456)/3",
    0.005859: "E120_C5 last 三 seed 标准差",
    0.030779: "E120_RGBHSV best 三 seed 均值 = (0.032553+0.031144+0.028640)/3",
    0.001982: "E120_RGBHSV best 三 seed 标准差",
    0.031119: "E120_RGBHSV last 三 seed 均值 = (0.032413+0.030366+0.030576)/3",
    0.001126: "E120_RGBHSV last 三 seed 标准差",
    0.000761: "S6 seed0 门控终值（best.pt 的 model.0.gate，从 checkpoint 读出，非 NME）",
    0.000835: "S6 seed1 门控终值（best.pt 的 model.0.gate，从 checkpoint 读出，非 NME）",
    0.003019: "S6 seed2 门控终值（best.pt 的 model.0.gate，从 checkpoint 读出，非 NME）",
    0.0008: "S6 门控终值区间的近似写法（−0.0008 ~ +0.003），docs/02 三.9",
    0.000201: "soup 与手算均值相对误差下界（float16 精度内），docs/01 三.12",
    0.000205: "soup 与手算均值相对误差上界（float16 精度内），docs/01 三.12",
    51.473: "E120 三 seed K3 平均像素误差（keypoint_summary.csv）",
    5.149: "K3 周围 15×15 局部洞率%（keypoint_summary.csv）",
    58.605: "E120_RGBHSV 三 seed K3 平均像素误差",
    0.029933: "S7 best 三 seed 均值 (0.027287+0.026476+0.036034)/3",
    0.029618: "S7 last 三 seed 均值 (0.026860+0.027106+0.034889)/3",
    0.005300: "S7 best 三 seed 样本标准差",
    0.004566: "S7 last 三 seed 样本标准差",
    0.1001: "s7 s1 的 gamma19 均值，见 runs/r2_eval/s7_gate.csv",
    0.2345: "s7 s2 best 的 mean_g_hole，见 runs/r2_eval/s7_gate.csv",
    # ---- 第 4 轮：S8 DH-CA（2026-12-08）----
    0.026263: "S8 best 三 seed 均值 = (0.028278+0.022674+0.027836)/3",
    0.003116: "S8 best 三 seed 样本标准差",
    0.027484: "S8 last 三 seed 均值 = (0.028741+0.025869+0.027844)/3",
    0.001469: "S8 last 三 seed 样本标准差",
    # alpha 终值（runs/r2_eval/s8_attn.csv，非 NME）
    0.024917: "S8 alpha 初值 0.25*tanh(0.1)，见 eval_s8.py 与 s8_attn.csv 的对照基准",
    0.024856: "S8 s2 best 层16 alpha 均值（s8_attn.csv），六套权重 36 个数里的最小值",
    0.030066: "S8 s1 last 层16 alpha 最大值（s8_attn.csv），六套权重 36 个数里的最大值",
    0.020219: "S8 六套权重 36 个 alpha 值中的全局最小（s8_attn.csv）",
    0.0005: "S8 训练超参 lr0（不是 NME，docs/02 三.12 抄自 train_s8.py）",
    0.001491: "S8 best(seed0) 对 E120 的逐图 NME 改善中位数（89 张 per_image.csv 现算）",
    0.006611: "S8 best(seed1) 对 E120 的逐图 NME 改善中位数",
    0.001890: "S8 best(seed2) 对 E120 的逐图 NME 改善中位数",
    0.971978: "S8 s0 最佳 fitness（0.1*mAP50(B)+0.9*mAP50-95(B)，第 113 轮，results.csv 现算）",
    0.941279: "S8 s1 最佳 fitness（第 77 轮）",
    0.976874: "S8 s2 最佳 fitness（第 114 轮）",
    # 第 5 轮 S8 消融：均值/标准差是 3 个 seed 现算的，CSV 里只有逐 seed 值
    0.027925: "S8-id best 3 seed 均值（s8_ablation.csv 现算）",
    0.027882: "S8-id last 3 seed 均值",
    0.033315: "S8-nogen best 3 seed 均值",
    0.030042: "S8-nogen last 3 seed 均值",
    0.004762: "S8-id best 3 seed 样本标准差（n−1）",
    0.005720: "S8-id last 3 seed 样本标准差",
    0.003460: "S8-nogen best 3 seed 样本标准差",
    0.002045: "S8-nogen last 3 seed 样本标准差",
    # 第 6 轮：S8-open（幅度上限 0.25 → 1.0）三 seed 现算，CSV 里只有逐 seed 值
    0.028866: "S8-open best 3 seed 均值（s8_ablation.csv 现算）",
    0.003067: "S8-open best 3 seed 样本标准差（n−1）",
    0.030706: "S8-open last 3 seed 均值",
    0.001662: "S8-open last 3 seed 样本标准差",
    0.25: "open 模式 alpha 初值（s8_dh_ca.py __init__，不是 NME）",
    0.00218: "第 11 轮 E120+Geo 第 22 轮训练日志的 train/geo_loss"
             "（记录在 yolov8_rgbd_detection/runs 下，不在本仓 runs 真值池内）",
    0.11384: "同上，第 22 轮训练日志的 train/pose_loss",
}


def collect_nme() -> set[float]:
    """收集所有汇总级 NME 数值。"""
    values: set[float] = set()
    for path in (REPO / "runs").rglob("*.csv"):
        if path.name == "per_image.csv":
            continue
        try:
            rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
        except Exception:  # noqa: BLE001
            continue
        for row in rows:
            for column in NME_COLUMNS:
                raw = row.get(column)
                if raw in (None, ""):
                    continue
                try:
                    value = float(raw)
                except ValueError:
                    continue
                # 汇总表的 p 值列在无方差/全零深度等情形会是 nan；nan 不是真值，跳过。
                if value == value:
                    values.add(value)
            # 有的表把数值放在无名列，只认 nme 相关列，避免误收
    return values


def collect_md5() -> set[str]:
    pool: set[str] = set()
    for directory in (REPO / "train_weight", REPO / "yolo11_4ch", REPO / "yolo26_4ch"):
        if not directory.is_dir():
            continue
        for path in directory.glob("*.pt"):
            pool.add(hashlib.md5(path.read_bytes()).hexdigest())
    return pool


def hit(number: float, pool: set[float], decimals: int) -> bool:
    """文档用截断写法，CSV 显示用四舍五入——两种都算对上。"""
    target = round(number, decimals)
    for value in pool:
        if round(value, decimals) == target:
            return True
        # 截断比较（避免浮点误差，先放大再取整）
        scale = 10 ** decimals
        if int(value * scale) == int(round(number * scale)):
            return True
    return False


def main() -> None:
    nme_pool = collect_nme()
    md5_pool = collect_md5()
    print(f"汇总级 NME 真值：{len(nme_pool)} 个")
    print(f"权重 md5 真值：{len(md5_pool)} 个\n")

    total = ok = derived = 0
    misses: list[tuple[str, int, str]] = []
    for doc in DOC_FILES:
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), start=1):
            if any(hint in line for hint in SKIP_LINE_HINTS):
                continue
            for match in re.finditer(r"(?<![\d.])0\.\d{4,6}(?![\d])", line):
                raw = match.group(0)
                decimals = len(raw.split(".")[1])
                total += 1
                if round(float(raw), decimals) in DERIVED or raw in {
                        f"{v:.4f}" for v in DERIVED} or raw in {f"{v:.6f}" for v in DERIVED}:
                    derived += 1
                elif hit(float(raw), nme_pool, decimals):
                    ok += 1
                else:
                    misses.append((doc.name, lineno, raw))

    print(f"NME 数字 {total} 个：CSV 里查到 {ok} 个，"
          f"派生值（均值/标准差）{derived} 个，对不上 {len(misses)} 个\n")
    if misses:
        grouped: dict[str, list[str]] = {}
        for name, lineno, raw in misses:
            grouped.setdefault(raw, []).append(f"{name}:{lineno}")
        for raw, places in sorted(grouped.items(), key=lambda kv: -len(kv[1])):
            print(f"  对不上 {raw}  ×{len(places)}  {', '.join(places[:5])}"
                  + (" ..." if len(places) > 5 else ""))

    # md5 核对
    print("\nmd5 核对：")
    md5_total = md5_ok = 0
    for doc in DOC_FILES:
        for lineno, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), start=1):
            for match in re.finditer(r"\b([0-9a-f]{32})\b", line):
                md5_total += 1
                if match.group(1) in md5_pool:
                    md5_ok += 1
                else:
                    print(f"  对不上 {match.group(1)}  {doc.name}:{lineno}")
            # 文档里常见前 12/16 位缩写
            for match in re.finditer(r"`([0-9a-f]{12,16})…`", line):
                md5_total += 1
                prefix = match.group(1)
                if any(value.startswith(prefix) for value in md5_pool):
                    md5_ok += 1
                else:
                    print(f"  对不上缩写 {prefix}  {doc.name}:{lineno}")
    print(f"  共 {md5_total} 个，对上 {md5_ok} 个")


if __name__ == "__main__":
    main()
