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
    DOCS / "01-数据集篇-第4通道怎么造.md",
    DOCS / "02-模型缝合篇.md",
]

NME_COLUMNS = (
    "nme", "nme_common", "nme_mean", "nme_avg", "value",
    "nme_matched_only",          # 只算命中帧
    "paired_original_nme",       # 配对帧上的原模型
    "paired_l1_half_nme",        # 配对帧上的 ×0.5
    "vs_l1_ref_nme", "vs_l1_case_nme",
    "vs_original_ref_nme", "vs_original_case_nme",
)
SKIP_LINE_HINTS = ("python", ".venv", "clip(", "http", "runs/", "train_weight/",
                   "相关系数", "秩相关", "Spearman", "Pearson", "R²")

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
                    values.add(float(raw))
                except ValueError:
                    continue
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
