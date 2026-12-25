"""汇总 A08 纯 P5 注意力的 best/last 结果，并与 A02 同 seed RGBD/RGB 配对。"""
from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

from a08_p5_attn import GROUPS
from collect_a021 import DATA, REPO, SEEDS

ROOT = REPO / "runs" / "a08_p5_attn"
A02 = REPO / "runs" / "ch1_diag_test" / "raw" / "A02"
EXPECTED = {"hand": 89, "abd": 20}


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path: Path, rows, overwrite: bool = False):
    if not rows:
        raise ValueError(f"拒绝写空表：{path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w" if overwrite else "x", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value):
    return str(value).strip().lower() == "true"


def finite_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def config_ok(path: Path, part: str, models):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    expected = EXPECTED[part]
    if (
        cfg.get("split") != "test"
        or Path(cfg.get("dataset_root", "")).resolve() != DATA[part][0].resolve()
        or int(cfg.get("total_images", -1)) != expected
        or float(cfg.get("conf", -1)) != 0.05
        or float(cfg.get("match_iou", -1)) != 0.50
        or int(cfg.get("imgsz", -1)) != 640
    ):
        raise ValueError(f"评测配置不一致：{path} {cfg}")
    rows = read_csv(path.parent / "summary.csv")
    if [r["model"] for r in rows] != list(models):
        raise ValueError(f"模型清单不符：{path.parent} {[r['model'] for r in rows]}")


def read_eval(base: Path, part: str, models):
    expected = EXPECTED[part]
    config_ok(base / "run_config.json", part, models)
    summary = read_csv(base / "summary.csv")
    per_image = read_csv(base / "per_image.csv")
    if len(per_image) != expected:
        raise ValueError(f"per_image 行数不符：{base} {len(per_image)} != {expected}")
    by_kind = {}
    for row in summary:
        kind = row["model"]
        total, matched = int(row["total"]), int(row["matched"])
        if total != expected or matched < 0 or matched > total:
            raise ValueError(f"命中数非法：{base} {kind} {matched}/{total}")
        vals = [
            float(p[f"{kind}_nme"])
            for p in per_image
            if parse_bool(p[f"{kind}_matched"])
        ]
        if len(vals) != matched:
            raise ValueError(f"逐图命中数与 summary 不符：{base} {kind} {len(vals)} vs {matched}")
        nme = finite_float(row.get("nme"))
        if matched == 0:
            if vals:
                raise ValueError(f"零命中却出现 NME：{base} {kind}")
        else:
            if nme is None or any(not np.isfinite(v) for v in vals):
                raise ValueError(f"NME 非有限：{base} {kind}")
            mean = statistics.mean(vals)
            if abs(mean - nme) > 1e-8:
                raise ValueError(f"summary nme 与逐图均值不符：{base} {kind} {nme} vs {mean}")
        by_kind[kind] = (nme, matched, total)
    return by_kind


def stat_row(group, kind, values, hits):
    mode, net, part = group.rsplit("_", 2)
    arr = np.array([values[(group, seed, kind)] for seed in SEEDS], dtype=float)
    return {
        "group": group,
        "mode": mode,
        "backbone": net,
        "part": part,
        "kind": kind,
        "n_seeds": len(SEEDS),
        "nme_mean": float(arr.mean()),
        "nme_std_sample": float(arr.std(ddof=1)),
        "nme_min": float(arr.min()),
        "nme_max": float(arr.max()),
        "hits": ";".join(f"{m}/{t}" for m, t in hits),
        "seeds": ";".join(str(seed) for seed in SEEDS),
        "seed_nme": ";".join(f"{x:.9f}" for x in arr),
        "source": "last" if kind == "last" else "best",
    }


def paired_row(group, kind, cand, base, part, ref):
    av = np.array([cand[(group, seed, kind)] for seed in SEEDS], dtype=float)
    bv = np.array([base[(part, group.rsplit("_", 2)[1], ref, seed)] for seed in SEEDS], dtype=float)
    delta = (av.mean() / bv.mean() - 1.0) * 100.0
    return {
        "group": group,
        "mode": group.rsplit("_", 2)[0],
        "backbone": group.rsplit("_", 2)[1],
        "part": part,
        "kind": kind,
        "reference": f"a02_{part}_{group.rsplit('_',2)[1]}_{ref}_last",
        "n_seeds": len(SEEDS),
        "cand_mean": float(av.mean()),
        "cand_std_sample": float(av.std(ddof=1)),
        "base_mean": float(bv.mean()),
        "base_std_sample": float(bv.std(ddof=1)),
        "delta_pct": float(delta),
        "wins": int(np.sum(av < bv)),
        "wins_str": f"{int(np.sum(av < bv))}/{len(SEEDS)}",
        "p_paired": float(ttest_rel(av, bv).pvalue),
        "seed_deltas_pct": ";".join(f"{x:.6f}" for x in (av / bv - 1.0) * 100.0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="允许重写已有汇总文件")
    args = parser.parse_args()
    values = {}
    hit_values = {}
    base_values = {}

    for group in GROUPS:
        _, net, part = group.rsplit("_", 2)
        expected = EXPECTED[part]
        for seed in SEEDS:
            dest = ROOT / group / f"s{seed}" / "eval"
            by_kind = read_eval(dest, part, ("best", "last"))
            for kind in ("best", "last"):
                nme, matched, total = by_kind[kind]
                if matched > 0 and nme is None:
                    raise ValueError(f"候选有命中但无 NME：{dest} {kind}")
                values[(group, seed, kind)] = nme if matched > 0 else float("nan")
                hit_values[(group, seed, kind)] = (matched, total)
            for ref in ("rgbd", "rgb"):
                bdir = A02 / f"{part}_{net}_{ref}" / f"s{seed}"
                if not (bdir / "summary.csv").is_file() or not (bdir / "run_config.json").is_file():
                    raise FileNotFoundError(f"缺 A02 标尺：{bdir}")
                bby = read_eval(bdir, part, ("last",))
                bnme, bm, bt = bby["last"]
                if bm != expected or bt != expected:
                    raise ValueError(f"A02 标尺未满命中：{bdir} {bm}/{bt}")
                base_values[(part, net, ref, seed)] = bnme

    stats_rows = []
    paired_rows = []
    for group in GROUPS:
        _, net, part = group.rsplit("_", 2)
        for kind in ("best", "last"):
            stats_rows.append(
                stat_row(group, kind, values, [hit_values[(group, seed, kind)] for seed in SEEDS])
            )
            for ref in ("rgbd", "rgb"):
                paired_rows.append(paired_row(group, kind, values, base_values, part, ref))

    write_csv(ROOT / "summary_stats.csv", stats_rows, overwrite=args.force)
    write_csv(ROOT / "paired_vs_a02.csv", paired_rows, overwrite=args.force)
    print(f"A08 汇总完成：{len(stats_rows)} 行描述统计，{len(paired_rows)} 行配对结果", flush=True)


if __name__ == "__main__":
    main()
