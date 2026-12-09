"""第 10 轮统计：跨骨干配对对比（v8 / v11 各 3 seed，E120 基线 vs 加了 DH-CA 的 S8）。

输入：
    runs/r2_eval/r10_summary.csv        （collect_r10.py 生成）
    runs/r2_eval/<dir>/per_image.csv    （逐图 NME，用于逐图胜负）
    runs/r2_eval/model_cost.csv         （参数量与 GFLOPs）
    runs/r2_eval/fps_bench_r10.csv      （推理延迟与 FPS）
输出：
    runs/r2_eval/r10_core_table.csv     每骨干每方法的 3-seed 均值/标准差/Δ/胜率/逐图胜负/参数量/FPS
    runs/r2_eval/r10_keypoints.csv      K0~K6 的逐点均值与中位数（E120 vs S8）
    runs/r2_eval/r10_pertest.csv        配对 t 检验与 Wilcoxon（逐 seed NME）
"""

from __future__ import annotations

import csv
import statistics
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parent
R2_EVAL = REPO / "runs" / "r2_eval"

BACKBONES = ("v8", "v11")
METHODS = ("e120", "s8")
SEEDS = (0, 1, 2)
KINDS = ("best", "last")
KP_FIELDS = [f"k{i}_px" for i in range(7)]


def read_csv(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_per_image(dirname: str) -> dict[str, dict]:
    """读 per_image.csv，剥掉权重名前缀（best_nme / last_nme → nme）。"""
    rows = read_csv(R2_EVAL / dirname / "per_image.csv")
    if not rows:
        return {}
    prefix = next((c[:-4] for c in rows[0] if c.endswith("_nme")), "")
    out = {}
    for row in rows:
        fixed = {}
        for key, value in row.items():
            if prefix and key.startswith(prefix + "_"):
                key = key[len(prefix) + 1:]
            fixed[key] = value
        out[fixed["image"]] = fixed
    return out


def mean_std(values: list[float]) -> tuple[float, float]:
    if not values:
        return float("nan"), float("nan")
    if len(values) == 1:
        return values[0], 0.0
    return statistics.fmean(values), statistics.stdev(values)


def main() -> None:
    summary = read_csv(R2_EVAL / "r10_summary.csv")
    if not summary:
        raise SystemExit("缺 runs/r2_eval/r10_summary.csv，先跑 collect_r10.py")

    cost = read_csv(R2_EVAL / "model_cost.csv")
    fps_rows = read_csv(R2_EVAL / "fps_bench_r10.csv")
    fps = {r["model"]: r for r in fps_rows}

    def cost_of(backbone: str, group: str) -> dict:
        """从 model_cost.csv 里按「骨干 + 组名」取一行（第 10 轮起该文件有 backbone 列）。"""
        for r in cost:
            if r.get("backbone") == backbone and r.get("group") == group:
                return r
        return {}

    BASELINE_GROUP = {"v26": "D0", "v8": "v8_E120", "v11": "v11_E120"}
    S8_GROUP = {"v26": "S8-full", "v8": "v8_S8", "v11": "v11_S8"}

    def pick(backbone: str, method: str, seed: int, kind: str) -> dict | None:
        for r in summary:
            if r["backbone"] == backbone and r["method"] == method and int(r["seed"]) == seed and r["kind"] == kind:
                return r
        return None

    # ---------------------------------------------------------------- 核心表
    core_rows = []
    for backbone in BACKBONES:
        for kind in KINDS:
            base = [pick(backbone, "e120", s, kind) for s in SEEDS]
            s8 = [pick(backbone, "s8", s, kind) for s in SEEDS]
            base_nme = [float(r["nme"]) for r in base if r]
            s8_nme = [float(r["nme"]) for r in s8 if r]
            if len(base_nme) != len(SEEDS) or len(s8_nme) != len(SEEDS):
                print(f"[警告] {backbone} {kind} 有缺行：E120={len(base_nme)} S8={len(s8_nme)}")
            b_mean, b_std = mean_std(base_nme)
            s_mean, s_std = mean_std(s8_nme)
            deltas = [(s / b - 1) * 100 for b, s in zip(base_nme, s8_nme)]
            wins = [1 for d in deltas if d < 0]
            mean_delta = (s_mean / b_mean - 1) * 100 if base_nme else float("nan")

            # 逐图胜负：3 个 seed 的 89 张两两对上
            win = lose = tie = 0
            for seed in SEEDS:
                b_pi = read_per_image(f"r10_{backbone}_e120_s{seed}_{kind}")
                s_pi = read_per_image(f"r10_{backbone}_s8_s{seed}_{kind}")
                for name, brow in b_pi.items():
                    srow = s_pi.get(name)
                    if not srow:
                        continue
                    bv, sv = float(brow["nme"]), float(srow["nme"])
                    if sv < bv:
                        win += 1
                    elif sv > bv:
                        lose += 1
                    else:
                        tie += 1

            cost_key = S8_GROUP.get(backbone, "")
            base_cost = cost_of(backbone, BASELINE_GROUP.get(backbone, ""))
            s8_cost = cost_of(backbone, cost_key)
            fps_base = fps.get(f"{backbone}_E120", {})
            fps_s8 = fps.get(f"{backbone}_S8", {})
            core_rows.append({
                "backbone": backbone,
                "kind": kind,
                "e120_mean": round(b_mean, 6), "e120_std": round(b_std, 6),
                "s8_mean": round(s_mean, 6), "s8_std": round(s_std, 6),
                "delta_pct_mean": round(mean_delta, 2),
                "per_seed_delta_pct": " / ".join(f"{d:+.2f}" for d in deltas),
                "wins_of_3": f"{len(wins)}/3",
                "img_win": win, "img_lose": lose, "img_tie": tie,
                "img_win_rate_pct": round(win / (win + lose) * 100, 2) if win + lose else "",
                "params_e120": base_cost.get("params", ""), "params_s8": s8_cost.get("params", ""),
                "params_delta": s8_cost.get("params_delta", ""),
                "gflops_train_s8": s8_cost.get("gflops_train", ""),
                "fps_e120": fps_base.get("graph_fps", ""), "fps_s8": fps_s8.get("graph_fps", ""),
            })

    # ---------------------------------------------------------------- 逐关键点
    kp_rows = []
    for backbone in BACKBONES:
        for kind in KINDS:
            row = {"backbone": backbone, "kind": kind}
            for kp in KP_FIELDS:
                b_vals = [float(pick(backbone, "e120", s, kind)[kp]) for s in SEEDS if pick(backbone, "e120", s, kind)]
                s_vals = [float(pick(backbone, "s8", s, kind)[kp]) for s in SEEDS if pick(backbone, "s8", s, kind)]
                row[f"{kp}_e120_mean"] = round(statistics.fmean(b_vals), 4) if b_vals else ""
                row[f"{kp}_s8_mean"] = round(statistics.fmean(s_vals), 4) if s_vals else ""
                row[f"{kp}_delta_pct"] = (round((statistics.fmean(s_vals) / statistics.fmean(b_vals) - 1) * 100, 1)
                                          if b_vals and s_vals else "")
                row[f"{kp}_e120_median"] = round(statistics.median(b_vals), 4) if b_vals else ""
                row[f"{kp}_s8_median"] = round(statistics.median(s_vals), 4) if s_vals else ""
            kp_rows.append(row)

    # ---------------------------------------------------------------- 配对检验
    pertest_rows = []
    try:
        from scipy import stats as sps
    except Exception:  # noqa: BLE001
        sps = None
    for backbone in BACKBONES:
        for kind in KINDS:
            b = [float(pick(backbone, "e120", s, kind)["nme"]) for s in SEEDS if pick(backbone, "e120", s, kind)]
            s = [float(pick(backbone, "s8", s, kind)["nme"]) for s in SEEDS if pick(backbone, "s8", s, kind)]
            row = {"backbone": backbone, "kind": kind, "n_seed": len(b),
                   "e120_mean": round(statistics.fmean(b), 6) if b else "",
                   "s8_mean": round(statistics.fmean(s), 6) if s else "",
                   "t_stat": "", "t_p": "", "wilcoxon_W": "", "wilcoxon_p": ""}
            if sps and len(b) >= 2 and len(s) == len(b):
                t_stat, t_p = sps.ttest_rel(s, b)
                row["t_stat"], row["t_p"] = round(t_stat, 4), round(t_p, 6)
                if any(x != y for x, y in zip(s, b)):
                    w_stat, w_p = sps.wilcoxon(s, b)
                    row["wilcoxon_W"], row["wilcoxon_p"] = round(w_stat, 3), round(w_p, 6)
            pertest_rows.append(row)

    # ---------------------------------------------------------------- 落盘 + 打印
    def dump(name: str, rows: list[dict]) -> None:
        path = R2_EVAL / name
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"落盘 {path}  {path.stat().st_size} B  {len(rows)} 行")

    dump("r10_core_table.csv", core_rows)
    dump("r10_keypoints.csv", kp_rows)
    dump("r10_pertest.csv", pertest_rows)

    print("\n=== 核心表 ===")
    print(f"{'骨干':<6}{'权重':<6}{'E120 均值':>12}{'E120 σ':>10}{'S8 均值':>11}{'S8 σ':>10}"
          f"{'Δ%':>8}{'胜':>5}{'逐图胜负':>12}{'K3 E120':>10}{'K3 S8':>9}{'FPS 增量%':>10}")
    for r in core_rows:
        kp = next(k for k in kp_rows if k["backbone"] == r["backbone"] and k["kind"] == r["kind"])
        fps_delta = ""
        if r["fps_e120"] and r["fps_s8"]:
            fps_delta = f"{(float(r['fps_s8']) / float(r['fps_e120']) - 1) * 100:+.1f}"
        print(f"{r['backbone']:<6}{r['kind']:<6}{r['e120_mean']:>12.6f}{r['e120_std']:>10.6f}"
              f"{r['s8_mean']:>11.6f}{r['s8_std']:>10.6f}{r['delta_pct_mean']:>+8.2f}{r['wins_of_3']:>5}"
              f"{str(r['img_win']) + ':' + str(r['img_lose']):>12}"
              f"{kp['k3_px_e120_mean']:>10}{kp['k3_px_s8_mean']:>9}{fps_delta:>10}")


def three_gen_table() -> None:
    """三代并排总表：v26 取第 6 轮 5-seed 里的前 3 seed（与 v8/v11 同种子），v8/v11 取本轮。

    输出 runs/r2_eval/r10_three_gen.csv —— 论文/汇报直接贴的那张表。
    """
    r6 = read_csv(R2_EVAL / "s8_5seed.csv")
    r10 = read_csv(R2_EVAL / "r10_summary.csv")
    cost = read_csv(R2_EVAL / "model_cost.csv")
    fps_r10 = {r["model"]: r for r in read_csv(R2_EVAL / "fps_bench_r10.csv")}
    fps_r7 = {r["model"]: r for r in read_csv(R2_EVAL / "fps_bench.csv")}

    def cost_of(backbone: str, group: str) -> dict:
        for r in cost:
            if r.get("backbone") == backbone and r.get("group") == group:
                return r
        return {}

    rows = []
    for backbone, base_group, s8_group in (("v26", "E120", "S8-full"),
                                           ("v8", "v8_E120", "v8_S8"),
                                           ("v11", "v11_E120", "v11_S8")):
        for kind in KINDS:
            if backbone == "v26":
                b_nme = [float(r["nme"]) for r in r6
                         if r["group"] == base_group and r["weights"] == kind and int(r["seed"]) in SEEDS]
                s_nme = [float(r["nme"]) for r in r6
                         if r["group"] == s8_group and r["weights"] == kind and int(r["seed"]) in SEEDS]
                k3 = [float(r["k3_px"]) for r in r6
                      if r["group"] == s8_group and r["weights"] == kind and int(r["seed"]) in SEEDS]
                k3_base = [float(r["k3_px"]) for r in r6
                           if r["group"] == base_group and r["weights"] == kind and int(r["seed"]) in SEEDS]
            else:
                b_nme = [float(r["nme"]) for r in r10
                         if r["backbone"] == backbone and r["method"] == "e120" and r["kind"] == kind]
                s_nme = [float(r["nme"]) for r in r10
                         if r["backbone"] == backbone and r["method"] == "s8" and r["kind"] == kind]
                k3 = [float(r["k3_px"]) for r in r10
                      if r["backbone"] == backbone and r["method"] == "s8" and r["kind"] == kind]
                k3_base = [float(r["k3_px"]) for r in r10
                           if r["backbone"] == backbone and r["method"] == "e120" and r["kind"] == kind]
            if not b_nme or not s_nme:
                print(f"[警告] 三代表缺 {backbone} {kind}")
                continue
            b_mean, b_std = mean_std(b_nme)
            s_mean, s_std = mean_std(s_nme)
            wins = sum(1 for b, s in zip(b_nme, s_nme) if s < b)
            base_cost = cost_of(backbone, base_group)
            s8_cost = cost_of(backbone, s8_group)
            if backbone == "v26":
                fps_base = fps_r7.get("E120 (4 通道基线)", {}).get("graph_fps", "")
                fps_s8 = fps_r7.get("S8-full (DH-CA, 5 通道)", {}).get("graph_fps", "")
            else:
                fps_base = fps_r10.get(f"{backbone}_E120", {}).get("graph_fps", "")
                fps_s8 = fps_r10.get(f"{backbone}_S8", {}).get("graph_fps", "")
            rows.append({
                "backbone": backbone, "kind": kind,
                "params_base": base_cost.get("params", ""), "params_s8": s8_cost.get("params", ""),
                "params_delta": s8_cost.get("params_delta", ""),
                "gflops_train_base": base_cost.get("gflops_train", ""),
                "gflops_train_s8": s8_cost.get("gflops_train", ""),
                "nme_base_mean": round(b_mean, 6), "nme_base_std": round(b_std, 6),
                "nme_s8_mean": round(s_mean, 6), "nme_s8_std": round(s_std, 6),
                "delta_pct": round((s_mean / b_mean - 1) * 100, 2),
                "wins_of_3": f"{wins}/3",
                "k3_base": round(statistics.fmean(k3_base), 2) if k3_base else "",
                "k3_s8": round(statistics.fmean(k3), 2) if k3 else "",
                "fps_base": fps_base, "fps_s8": fps_s8,
                "fps_delta_pct": (round((float(fps_s8) / float(fps_base) - 1) * 100, 2)
                                  if fps_base and fps_s8 else ""),
            })

    path = R2_EVAL / "r10_three_gen.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\n落盘 {path}  {path.stat().st_size} B  {len(rows)} 行")
    print(f"{'骨干':<6}{'权重':<6}{'基线 NME':>12}{'S8 NME':>11}{'Δ%':>8}{'胜':>5}{'K3 基线':>9}{'K3 S8':>8}"
          f"{'FPS 基线':>10}{'FPS S8':>9}")
    for r in rows:
        print(f"{r['backbone']:<6}{r['kind']:<6}{r['nme_base_mean']:>12.6f}{r['nme_s8_mean']:>11.6f}"
              f"{r['delta_pct']:>+8.2f}{r['wins_of_3']:>5}{r['k3_base']:>9}{r['k3_s8']:>8}"
              f"{r['fps_base']:>10}{r['fps_s8']:>9}")


if __name__ == "__main__":
    main()
    three_gen_table()
