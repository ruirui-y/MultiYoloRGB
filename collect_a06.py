"""汇总 A06 RG-Gate 12 次训练：与 A02 同种子标尺、置零敏感度和门控统计。

只读既有评测目录，缺文件、不满命中、口径不一致或混入错误模型直接报错；
不覆盖旧实验，不自动提交。
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import ttest_rel

from a06_rggate import GROUPS
from collect_a021 import DATA, REPO, SEEDS
from train_a06 import dataset_hash, md5

ROOT = REPO / "runs" / "a06_rggate"
A02 = REPO / "runs" / "ch1_diag_test" / "raw" / "A02"
NETS = ("v8", "v11")
PARTS = ("hand", "abd")
EXPECTED = {"hand": 89, "abd": 20}
CODE_FILES = (
    "a06_rggate.py", "train_a06.py", "eval_a06.py", "run_a06_queue.py",
    "collect_a06.py", "test_a06_units.py", "collect_a021.py", "test_all.py",
)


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


def parse_bool(v):
    return str(v).strip().lower() == "true"


def config_ok(path: Path, part: str, model_names):
    cfg = json.loads(path.read_text(encoding="utf-8"))
    expected = EXPECTED[part]
    if (cfg.get("split") != "test"
            or Path(cfg.get("dataset_root", "")).resolve() != DATA[part][0].resolve()
            or int(cfg.get("total_images", -1)) != expected
            or float(cfg.get("conf", -1)) != 0.05
            or float(cfg.get("match_iou", -1)) != 0.50
            or int(cfg.get("imgsz", -1)) != 640):
        raise ValueError(f"评测配置不一致：{path} {cfg}")
    if [r["model"] for r in read_csv(path.parent / "summary.csv")] != list(model_names):
        raise ValueError(f"模型清单不符：{path.parent}")


def normal_eval(group, seed):
    base = ROOT / group / f"s{seed}" / "eval"
    config_ok(base / "run_config.json", group.split("_")[2], ("best", "last"))
    return base


def zero_eval(group, seed):
    base = ROOT / group / f"s{seed}" / "zero_eval"
    config_ok(base / "run_config.json", group.split("_")[2], ("last",))
    return base


def baseline_dir(part, net, mode, seed):
    return A02 / f"{part}_{net}_{mode}" / f"s{seed}"


def read_eval(base: Path, part: str, expect_kinds):
    expected = EXPECTED[part]
    summary = read_csv(base / "summary.csv")
    if [r["model"] for r in summary] != list(expect_kinds):
        raise ValueError(f"模型清单不符：{base} {summary}")
    per_image = read_csv(base / "per_image.csv")
    if len(per_image) != expected:
        raise ValueError(f"per_image 行数不符：{base} {len(per_image)} != {expected}")
    rows = {r["model"]: r for r in summary}
    by_kind = {}
    for kind in expect_kinds:
        row = rows[kind]
        if int(row["total"]) != expected or int(row["matched"]) != expected:
            raise ValueError(f"未满命中：{base} {kind} {row['matched']}/{row['total']}")
        vals = [float(p[f"{kind}_nme"]) for p in per_image if parse_bool(p[f"{kind}_matched"])]
        if len(vals) != expected:
            raise ValueError(f"逐图命中数不符：{base} {kind} {len(vals)} != {expected}")
        mean = statistics.mean(vals)
        nme = float(row["nme"])
        if abs(mean - nme) > 1e-8:
            raise ValueError(f"summary nme 与逐图均值不符：{base} {kind} {nme} vs {mean}")
        by_kind[kind] = (nme, int(row["matched"]), int(row["total"]))
    return summary, per_image, by_kind


def paired(cand, base, seeds, kind, values):
    av = np.array([values[(cand, s, kind)] for s in seeds], dtype=float)
    bv = np.array([values[(base, s, kind)] for s in seeds], dtype=float)
    d = av - bv
    return {
        "n_seeds": len(seeds),
        "cand_mean": float(av.mean()),
        "cand_std": float(av.std(ddof=1)),
        "base_mean": float(bv.mean()),
        "base_std": float(bv.std(ddof=1)),
        "delta_pct": float((av.mean() / bv.mean() - 1.0) * 100.0),
        "wins": int(np.sum(av < bv)),
        "wins_str": f"{int(np.sum(av < bv))}/{len(seeds)}",
        "seed_deltas_pct": ";".join(f"{x:.6f}" for x in (av / bv - 1.0) * 100.0),
    }


def gate_means(base: Path):
    rows = read_csv(base / "gate_stats.csv")
    out = {}
    for row in rows:
        if int(row["n_images"]) != int(row["n_images"]):
            raise ValueError(f"n_images 非法：{base}")
        out[row["model"]] = float(row["mean"])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="允许重写已有汇总文件")
    args = parser.parse_args()
    out = ROOT
    out.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    per_image_rows = []
    zero_rows = []
    gate_rows = []
    values = {}
    baseline_values = {}

    for group in GROUPS:
        mode, net, part = group.split("_")
        expected = EXPECTED[part]
        for seed in SEEDS:
            nbase = normal_eval(group, seed)
            zbase = zero_eval(group, seed)
            summary, per_image, by_kind = read_eval(nbase, part, ("best", "last"))
            zsummary, zper_image, zby = read_eval(zbase, part, ("last",))
            ng = gate_means(nbase)
            zg = gate_means(zbase)
            if set(ng) != {"best", "last"} or set(zg) != {"last"}:
                raise ValueError(f"门控统计模型清单不符：{nbase} {zbase}")
            for kind in ("best", "last"):
                nme, matched, total = by_kind[kind]
                values[(group, seed, kind)] = nme
                summary_rows.append({
                    "group_id": group, "mode": mode, "backbone": net, "part": part,
                    "seed": seed, "kind": kind, "nme": f"{nme:.9f}",
                    "matched": matched, "total": total,
                    "hits_full": matched == total == expected,
                    "gate_mean": f"{ng[kind]:.12g}",
                    "normal_dir": str(nbase),
                })
                for pr in per_image:
                    m = parse_bool(pr[f"{kind}_matched"])
                    rec = {
                        "group_id": group, "mode": mode, "backbone": net, "part": part,
                        "seed": seed, "kind": kind, "model": kind,
                        "image": pr["image"], "matched": m,
                        "iou": pr.get(f"{kind}_iou", ""),
                        "nme": pr.get(f"{kind}_nme", ""),
                    }
                    for key in pr:
                        if key.startswith(f"{kind}_k") and key.endswith("_px"):
                            rec[key[len(kind) + 1:]] = pr[key]
                    per_image_rows.append(rec)
            on, om, ot = by_kind["last"]
            zn, zm, zt = zby["last"]
            zero_rows.append({
                "group_id": group, "mode": mode, "backbone": net, "part": part,
                "seed": seed, "kind": "last",
                "orig_nme": f"{on:.9f}", "zero_nme": f"{zn:.9f}",
                "delta_pct": f"{(zn / on - 1.0) * 100.0:.6f}",
                "orig_matched": om, "orig_total": ot,
                "zero_matched": zm, "zero_total": zt,
                "both_full_hits": om == zm == ot == zt == expected,
                "normal_gate_mean": f"{ng['last']:.12g}",
                "zero_gate_mean": f"{zg['last']:.12g}",
                "normal_dir": str(nbase), "zero_dir": str(zbase),
            })
            for kind in ("best", "last"):
                gate_rows.append({
                    "group_id": group, "backbone": net, "part": part, "seed": seed,
                    "model": kind, "gate_mean": f"{ng[kind]:.12g}",
                    "zero_gate_mean": f"{zg['last']:.12g}" if kind == "last" else "",
                })
            for bmode in ("rgbd", "rgb"):
                bdir = baseline_dir(part, net, bmode, seed)
                if not (bdir / "summary.csv").is_file() or not (bdir / "run_config.json").is_file():
                    raise FileNotFoundError(f"缺 A02 标尺：{bdir}")
                config_ok(bdir / "run_config.json", part, ("last",))
                _, _, bby = read_eval(bdir, part, ("last",))
                bnme, bm, bt = bby["last"]
                baseline_values[(net, part, bmode, seed)] = bnme

    pair_rows = []
    stats_rows = []
    for group in GROUPS:
        mode, net, part = group.split("_")
        for ref in ("rgbd", "rgb"):
            base = f"a02_{part}_{net}_{ref}"
            # baseline side lives outside the candidate namespace; build a tiny map per reference.
            for kind in ("best", "last"):
                # Baseline A02 only has last; compare candidate last with baseline last.
                if kind != "last":
                    continue
                av = np.array([values[(group, s, kind)] for s in SEEDS], dtype=float)
                bv = np.array([baseline_values[(net, part, ref, s)] for s in SEEDS], dtype=float)
                st = {
                    "group_id": group, "candidate": group, "baseline": base,
                    "backbone": net, "part": part, "kind": kind, "reference": ref,
                    "n_seeds": len(SEEDS), "cand_mean": float(av.mean()),
                    "cand_std": float(av.std(ddof=1)), "base_mean": float(bv.mean()),
                    "base_std": float(bv.std(ddof=1)),
                    "delta_pct": float((av.mean() / bv.mean() - 1.0) * 100.0),
                    "wins": int(np.sum(av < bv)),
                    "wins_str": f"{int(np.sum(av < bv))}/{len(SEEDS)}",
                    "seed_deltas_pct": ";".join(f"{x:.6f}" for x in (av / bv - 1.0) * 100.0),
                    "p_paired": float(ttest_rel(av, bv).pvalue),
                }
                pair_rows.append(st)
                stats_rows.append(st)
        # candidate descriptive stats for both kinds
        for kind in ("best", "last"):
            arr = np.array([values[(group, s, kind)] for s in SEEDS], dtype=float)
            stats_rows.append({
                "group_id": group, "candidate": group, "baseline": "",
                "backbone": net, "part": part, "kind": kind, "reference": "",
                "n_seeds": len(SEEDS), "cand_mean": float(arr.mean()),
                "cand_std": float(arr.std(ddof=1)), "base_mean": "",
                "base_std": "", "delta_pct": "",
                "wins": "", "wins_str": "", "seed_deltas_pct": "",
                "p_paired": "",
            })

    zsummary = []
    for group in GROUPS:
        rs = [r for r in zero_rows if r["group_id"] == group]
        o = np.array([float(r["orig_nme"]) for r in rs])
        z = np.array([float(r["zero_nme"]) for r in rs])
        zsummary.append({
            "group_id": group, "backbone": rs[0]["backbone"], "part": rs[0]["part"],
            "n_seeds": len(rs), "orig_mean": float(o.mean()), "orig_std": float(o.std(ddof=1)),
            "zero_mean": float(z.mean()), "zero_std": float(z.std(ddof=1)),
            "delta_mean_pct": float((z.mean() / o.mean() - 1.0) * 100.0),
            "worse_seeds": f"{int(np.sum(z > o))}/{len(rs)}",
            "better_seeds": f"{int(np.sum(z < o))}/{len(rs)}",
        })

    for name in ("summary.csv", "per_image.csv", "zero_depth_sens.csv", "zero_depth_summary.csv",
                 "paired_vs_a02.csv", "summary_stats.csv", "gate_stats.csv"):
        if (out / name).exists() and not args.force:
            raise FileExistsError(f"拒绝覆盖已有输出：{out / name}")
    write_csv(out / "summary.csv", summary_rows, args.force)
    write_csv(out / "per_image.csv", per_image_rows, args.force)
    write_csv(out / "zero_depth_sens.csv", zero_rows, args.force)
    write_csv(out / "zero_depth_summary.csv", zsummary, args.force)
    write_csv(out / "paired_vs_a02.csv", pair_rows, args.force)
    write_csv(out / "summary_stats.csv", stats_rows, args.force)
    write_csv(out / "gate_stats.csv", gate_rows, args.force)
    provenance = {
        "created_at": datetime.now().astimezone().isoformat(),
        "groups": list(GROUPS), "seeds": list(SEEDS),
        "data_sha256": {part: dataset_hash(part) for part in PARTS},
        "code_md5": {name: md5(REPO / name) for name in CODE_FILES if (REPO / name).is_file()},
        "summary_rows": len(summary_rows), "per_image_rows": len(per_image_rows),
        "zero_rows": len(zero_rows), "paired_rows": len(pair_rows),
        "a02_baseline_root": str(A02),
    }
    (out / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"A06 collect ok: {len(summary_rows)} summary, {len(per_image_rows)} per-image, "
          f"{len(zero_rows)} zero, {len(pair_rows)} paired -> {out}", flush=True)


if __name__ == "__main__":
    main()
