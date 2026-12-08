r"""S8 消融的统计汇总（第 5 轮，只读 CSV，不跑训练/评测）。

读 `runs/r2_eval/<目录>/summary.csv` 与 `per_image.csv`，算出：
    每组 × 每个权重（best/last）的 3-seed 均值 / 标准差 / 组内跨度
    相对 E120 的逐 seed 变化与均值变化
    逐图胜率（同一 seed 的两个模型，在同一张图上逐张比 NME）
    K0~K6 逐点中位像素误差（3 seed 平均）

目录命名沿用各轮评测的既有习惯（不改名、不重跑）：
    E120      best: e120_26_s{i}         last: e120_last_26_s{i}
    S8-full   best: s8_dhca_26_s{i}_best last: s8_dhca_26_s{i}_last
    S8-id     best: s8_id_26_s{i}_best   last: s8_id_26_s{i}_last
    S8-nogen  best: s8_nogen_26_s{i}_best last: s8_nogen_26_s{i}_last
    S8-open   best: s8_open_26_s{i}_best  last: s8_open_26_s{i}_last

用法：
    .venv\Scripts\python.exe s8_ablation_stats.py
"""

import csv
import statistics as st
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
R2 = REPO / "runs" / "r2_eval"
SEEDS = (0, 1, 2)
GROUP_ORDER = ["E120", "S8-full", "S8-id", "S8-nogen", "S8-open"]
DIRS = {
    ("E120", "best"): ("e120_26_s{seed}", "best"),
    ("E120", "last"): ("e120_last_26_s{seed}", "last"),
    ("S8-full", "best"): ("s8_dhca_26_s{seed}_best", "best"),
    ("S8-full", "last"): ("s8_dhca_26_s{seed}_last", "last"),
    ("S8-id", "best"): ("s8_id_26_s{seed}_best", "best"),
    ("S8-id", "last"): ("s8_id_26_s{seed}_last", "last"),
    ("S8-nogen", "best"): ("s8_nogen_26_s{seed}_best", "best"),
    ("S8-nogen", "last"): ("s8_nogen_26_s{seed}_last", "last"),
    ("S8-open", "best"): ("s8_open_26_s{seed}_best", "best"),
    ("S8-open", "last"): ("s8_open_26_s{seed}_last", "last"),
}


def read_csv(path: Path):
    if not path.is_file():
        return None
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def group_values(group: str, kind: str):
    """返回 (nme 列表, K 均值列表, per_image 路径列表)；缺目录返回 (None, None, None)。"""
    template, prefix = DIRS[(group, kind)]
    nmes, ks, per_images = [], [], []
    for seed in SEEDS:
        d = R2 / template.format(seed=seed)
        rows = read_csv(d / "summary.csv")
        if not rows:
            return None, None, None
        nmes.append(float(rows[0]["nme"]))
        ks.append([None if rows[0].get(f"k{i}_px") in (None, "") else float(rows[0][f"k{i}_px"])
                   for i in range(7)])
        per_images.append((d / "per_image.csv", prefix))
    return nmes, ks, per_images


def per_image_nme(path: Path, prefix: str):
    """从 per_image.csv 取某一列的逐图 NME（列名是 <前缀>_nme）。"""
    rows = read_csv(path)
    if not rows:
        return None
    col = f"{prefix}_nme"
    return {r["image"]: (None if r.get(col) in (None, "", "None") else float(r[col])) for r in rows}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    stats = {}
    for group in GROUP_ORDER:
        for kind in ("best", "last"):
            nmes, ks, per_images = group_values(group, kind)
            if nmes is None:
                print(f"[缺] {group} {kind}")
                continue
            stats[(group, kind)] = {
                "nmes": nmes,
                "mean": sum(nmes) / 3,
                # 标准差用样本口径（n−1），与前几轮的 D0 0.006165 / E120 0.000374 一致；
                # 组内跨度用 (max−min)/min，也是前几轮的算法（D0 43.93%）。
                "std": st.stdev(nmes),
                "span": (max(nmes) - min(nmes)) / min(nmes) * 100,
                "k": [sum(v[i] for v in ks) / 3 for i in range(7)],
                "per_image": per_images,
            }

    print("=" * 96)
    print("一、四组 × best/last（3 seed，89 张换人测试集，conf=0.05 imgsz=640 IoU>=0.5）")
    print(f"{'组':10s} {'权重':5s} {'s0':>10s} {'s1':>10s} {'s2':>10s} {'均值':>10s} {'std':>10s} {'跨度%':>7s}")
    for group in GROUP_ORDER:
        for kind in ("best", "last"):
            e = stats.get((group, kind))
            if not e:
                continue
            print(f"{group:10s} {kind:5s} {e['nmes'][0]:10.6f} {e['nmes'][1]:10.6f} {e['nmes'][2]:10.6f} "
                  f"{e['mean']:10.6f} {e['std']:10.6f} {e['span']:7.2f}")

    print("\n二、相对 E120 的逐 seed 变化（正 = 更差）")
    for group in GROUP_ORDER:
        if group == "E120":
            continue
        for kind in ("best", "last"):
            base, cur = stats.get(("E120", kind)), stats.get((group, kind))
            if not base or not cur:
                continue
            deltas = [(cur["nmes"][i] / base["nmes"][i] - 1) * 100 for i in range(3)]
            mean_delta = (cur["mean"] / base["mean"] - 1) * 100
            wins = sum(1 for d in deltas if d < 0)
            print(f"{group:10s} {kind:5s} 逐seed {deltas[0]:+7.2f}% {deltas[1]:+7.2f}% {deltas[2]:+7.2f}%"
                  f"   均值 {mean_delta:+7.2f}%   更低的 seed 数 {wins}/3")

    print("\n三、逐图胜率（同一 seed 同一张图比 NME；每组 3 seed 共 267 张）")
    for a, b in [("S8-full", "E120"), ("S8-id", "E120"), ("S8-nogen", "E120"),
                 ("S8-full", "S8-id"), ("S8-full", "S8-nogen")]:
        for kind in ("best", "last"):
            ea, eb = stats.get((a, kind)), stats.get((b, kind))
            if not ea or not eb:
                continue
            total = a_better = b_better = tie = 0
            for i in range(3):
                va = per_image_nme(ea["per_image"][i][0], ea["per_image"][i][1])
                vb = per_image_nme(eb["per_image"][i][0], eb["per_image"][i][1])
                if not va or not vb:
                    continue
                for image, x in va.items():
                    y = vb.get(image)
                    if x is None or y is None:
                        continue
                    total += 1
                    if abs(x - y) < 1e-12:
                        tie += 1
                    elif x < y:
                        a_better += 1
                    else:
                        b_better += 1
            if total:
                print(f"{a:10s} vs {b:9s} {kind:5s} 共 {total:3d} 张：{a} 更好 {a_better:3d} 张、"
                      f"{b} 更好 {b_better:3d} 张、持平 {tie}")

    print("\n四、K0~K6 逐点中位像素误差（3 seed 平均）")
    for kind in ("best", "last"):
        print(f"-- {kind} --")
        print("组".ljust(10) + "".join(f"{'K' + str(i):>8s}" for i in range(7)))
        for group in GROUP_ORDER:
            e = stats.get((group, kind))
            if not e:
                continue
            print(group.ljust(10) + "".join(f"{v:8.2f}" for v in e["k"]))


if __name__ == "__main__":
    main()
