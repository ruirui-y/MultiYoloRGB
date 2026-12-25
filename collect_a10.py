"""A10 汇总：A03 all_v11_hand + A06 rggate_v8_abd 的新 5 种子/合并 8 种子表。"""
from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

from collect_a021 import REPO, read_csv
from train_a08 import dataset_hash, md5
from train_a10 import GROUPS, ROOT, SEEDS_NEW, TEST_COUNTS

SEEDS_OLD = (0, 1, 2)
SEEDS_ALL = (0, 1, 2, 3, 4, 5, 6, 7)
BASELINE_SUMMARY = REPO / "runs" / "a05_confirm" / "summary.csv"
A03_EVAL_ROOT = REPO / "runs" / "ch1_diag_test" / "raw" / "A03" / "all_v11_hand"
A06_EVAL_ROOT = REPO / "runs" / "a06_rggate" / "rggate_v8_abd"


def save_csv(path: Path, rows):
    if not rows:
        raise RuntimeError(f"拒绝写入空表：{path}")
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def parse_bool(value):
    return str(value).strip().lower() == "true"


def check_eval_dir(dest: Path, expected: int, kinds):
    if not dest.is_dir():
        raise FileNotFoundError(f"缺评测目录：{dest}")
    for name in ("summary.csv", "run_config.json", "per_image.csv"):
        if not (dest / name).is_file():
            raise FileNotFoundError(f"缺评测产物：{dest / name}")
    cfg = json.loads((dest / "run_config.json").read_text(encoding="utf-8"))
    if (
        cfg.get("split") != "test"
        or int(cfg.get("total_images", -1)) != expected
        or float(cfg.get("conf", -1)) != 0.05
        or float(cfg.get("match_iou", -1)) != 0.50
        or int(cfg.get("imgsz", -1)) != 640
    ):
        raise ValueError(f"评测口径不符：{dest} {cfg}")
    rows = read_csv(dest / "summary.csv")
    if [r["model"] for r in rows] != list(kinds):
        raise ValueError(f"评测模型清单不符：{dest} {[r['model'] for r in rows]}")
    pim = read_csv(dest / "per_image.csv")
    if len(pim) != expected:
        raise ValueError(f"per_image 行数不符：{dest} {len(pim)} != {expected}")
    out = {}
    for row in rows:
        kind = row["model"]
        matched, total = int(row["matched"]), int(row["total"])
        nme = float(row["nme"])
        if total != expected:
            raise ValueError(f"总帧数不符：{dest} {kind} {total} != {expected}")
        vals = [
            float(p[f"{kind}_nme"])
            for p in pim
            if parse_bool(p.get(f"{kind}_matched", False))
        ]
        if len(vals) != matched:
            raise ValueError(f"逐图命中数与汇总不符：{dest} {kind} {len(vals)} != {matched}")
        if vals and abs(statistics.mean(vals) - nme) > 1e-8:
            raise ValueError(f"summary 与逐图均值不符：{dest} {kind}")
        out[kind] = {
            "nme": nme,
            "matched": matched,
            "total": total,
            "full": matched == total,
        }
    return out


def candidate_eval_path(group: str, seed: int) -> Path:
    if seed in SEEDS_OLD:
        if group == "all_v11_hand":
            return A03_EVAL_ROOT / f"s{seed}"
        return A06_EVAL_ROOT / f"s{seed}" / "eval"
    return ROOT / group / f"s{seed}" / "eval"


def zero_eval_path(group: str, seed: int) -> Path:
    if seed in SEEDS_OLD:
        if group == "all_v11_hand":
            return ROOT / "old_zero" / "all_v11_hand" / f"s{seed}"
        return A06_EVAL_ROOT / f"s{seed}" / "zero_eval"
    return ROOT / group / f"s{seed}" / "zero_eval"


def candidate_eval(group: str, seed: int, expected: int):
    kinds = ("last",) if seed in SEEDS_OLD and group == "all_v11_hand" else ("best", "last")
    return check_eval_dir(candidate_eval_path(group, seed), expected, kinds)


def zero_eval(group: str, seed: int, expected: int):
    return check_eval_dir(zero_eval_path(group, seed), expected, ("last",))


def load_baselines():
    rows = read_csv(BASELINE_SUMMARY)
    out = {}
    for row in rows:
        if row.get("kind") != "last":
            continue
        key = (row["group_id"], int(row["seed"]))
        if key in out:
            raise ValueError(f"A05 基线重复：{key}")
        out[key] = {
            "nme": float(row["nme"]),
            "matched": int(row["matched"]),
            "total": int(row["total"]),
            "eval_dir": row["eval_dir"],
        }
    return out


def paired_stats(rows):
    cand = np.array([r["cand_nme"] for r in rows], dtype=float)
    rgbd = np.array([r["rgbd_nme"] for r in rows], dtype=float)
    rgb = np.array([r["rgb_nme"] for r in rows], dtype=float)
    out = {
        "n_seeds": len(rows),
        "cand_mean": float(cand.mean()),
        "cand_std": float(cand.std(ddof=1)),
        "rgbd_mean": float(rgbd.mean()),
        "rgbd_std": float(rgbd.std(ddof=1)),
        "delta_rgbd_pct": float((cand.mean() / rgbd.mean() - 1.0) * 100.0),
        "wins_rgbd": int(np.sum(cand < rgbd)),
        "rgb_mean": float(rgb.mean()),
        "rgb_std": float(rgb.std(ddof=1)),
        "delta_rgb_pct": float((cand.mean() / rgb.mean() - 1.0) * 100.0),
        "wins_rgb": int(np.sum(cand < rgb)),
    }
    for name, base in (("rgbd", rgbd), ("rgb", rgb)):
        try:
            test = stats.ttest_rel(cand, base)
            out[f"p_{name}_t"] = float(test.pvalue)
        except Exception as exc:
            out[f"p_{name}_t"] = float("nan")
            out[f"p_{name}_error"] = repr(exc)
    out["cand_full_hits"] = all(r["cand_full"] for r in rows)
    out["rgbd_full_hits"] = all(r["rgbd_full"] for r in rows)
    out["rgb_full_hits"] = all(r["rgb_full"] for r in rows)
    return out


def zero_stats(rows):
    orig = np.array([r["cand_nme"] for r in rows], dtype=float)
    zero = np.array([r["zero_nme"] for r in rows], dtype=float)
    deltas = (zero / orig - 1.0) * 100.0
    return {
        "n_seeds": len(rows),
        "zero_orig_mean": float(orig.mean()),
        "zero_orig_std": float(orig.std(ddof=1)),
        "zero_nme_mean": float(zero.mean()),
        "zero_nme_std": float(zero.std(ddof=1)),
        "zero_delta_mean_pct": float(deltas.mean()),
        "zero_delta_std_pct": float(deltas.std(ddof=1)),
        "zero_worse_seeds": int(np.sum(zero > orig)),
        "zero_better_seeds": int(np.sum(zero < orig)),
        "zero_same_seeds": int(np.sum(zero == orig)),
        "zero_hits_full_seeds": int(sum(r["zero_full"] for r in rows)),
        "zero_hit_count_changed_seeds": int(
            sum(r["zero_matched"] != r["cand_matched"] for r in rows)
        ),
    }


def build_table(rows, window: str):
    out = []
    for group in GROUPS:
        if window == "new5":
            selected = [r for r in rows if r["group"] == group and r["seed"] in SEEDS_NEW]
        else:
            selected = [r for r in rows if r["group"] == group and r["seed"] in SEEDS_ALL]
        if not selected:
            raise RuntimeError(f"无候选行：{group} {window}")
        row = {
            "window": window,
            "group": group,
            "backbone": selected[0]["backbone"],
            "part": selected[0]["part"],
        }
        row.update(paired_stats(selected))
        row.update(zero_stats(selected))
        out.append(row)
    return out


def print_table(rows, title: str):
    print(f"\n{title}")
    print("group | seed mean±std | ΔRGBD | wins | p | ΔRGB | wins | p | hits | zero Δ | zero worse")
    for r in rows:
        print(
            f"{r['group']} | {r['cand_mean']:.9f}±{r['cand_std']:.9f} | "
            f"{r['delta_rgbd_pct']:+.3f}% | {r['wins_rgbd']}/{r['n_seeds']} | {r['p_rgbd_t']:.4g} | "
            f"{r['delta_rgb_pct']:+.3f}% | {r['wins_rgb']}/{r['n_seeds']} | {r['p_rgb_t']:.4g} | "
            f"cand_full={r['cand_full_hits']} | {r['zero_delta_mean_pct']:+.3f}%±{r['zero_delta_std_pct']:.3f}% | "
            f"{r['zero_worse_seeds']}/{r['n_seeds']} (zero_full={r['zero_hits_full_seeds']}/{r['n_seeds']})"
        )


def main():
    baselines = load_baselines()
    per_seed = []
    for group in GROUPS:
        _, net, part = group.rsplit("_", 2)
        expected = TEST_COUNTS[part]
        rgbd_group = f"early_{net}_{part}" if net == "v11" else f"native_{net}_{part}"
        rgb_group = f"rgb_{net}_{part}"
        for seed in SEEDS_ALL:
            cand = candidate_eval(group, seed, expected)["last"]
            rgbd_row = baselines.get((rgbd_group, seed))
            rgb_row = baselines.get((rgb_group, seed))
            if rgbd_row is None or rgb_row is None:
                raise FileNotFoundError(f"A05 基线缺失：{rgbd_group} / {rgb_group} s{seed}")
            if rgbd_row["total"] != expected or rgb_row["total"] != expected:
                raise ValueError(f"A05 基线总帧数不符：{group} s{seed}")
            if not (rgbd_row["matched"] == expected and rgb_row["matched"] == expected):
                raise ValueError(f"A05 基线未满命中：{group} s{seed}")
            zero = zero_eval(group, seed, expected)["last"]
            rec = {
                "group": group,
                "backbone": net,
                "part": part,
                "seed": seed,
                "cand_nme": cand["nme"],
                "cand_matched": cand["matched"],
                "cand_total": cand["total"],
                "cand_full": cand["full"],
                "rgbd_nme": rgbd_row["nme"],
                "rgbd_matched": rgbd_row["matched"],
                "rgbd_total": rgbd_row["total"],
                "rgbd_full": rgbd_row["matched"] == rgbd_row["total"],
                "rgb_nme": rgb_row["nme"],
                "rgb_matched": rgb_row["matched"],
                "rgb_total": rgb_row["total"],
                "rgb_full": rgb_row["matched"] == rgb_row["total"],
                "zero_nme": zero["nme"],
                "zero_matched": zero["matched"],
                "zero_total": zero["total"],
                "zero_full": zero["full"],
            }
            rec["zero_delta_pct"] = (rec["zero_nme"] / rec["cand_nme"] - 1.0) * 100.0
            rec["zero_worse"] = rec["zero_nme"] > rec["cand_nme"]
            rec["cand_eval_dir"] = str(candidate_eval_path(group, seed))
            rec["zero_eval_dir"] = str(zero_eval_path(group, seed))
            rec["rgbd_eval_dir"] = rgbd_row["eval_dir"]
            rec["rgb_eval_dir"] = rgb_row["eval_dir"]
            per_seed.append(rec)

    new5 = build_table(per_seed, "new5")
    all8 = build_table(per_seed, "all8")
    zero_rows = [
        {
            "group": r["group"],
            "backbone": r["backbone"],
            "part": r["part"],
            "seed": r["seed"],
            "orig_nme": r["cand_nme"],
            "zero_nme": r["zero_nme"],
            "delta_pct": r["zero_delta_pct"],
            "orig_matched": r["cand_matched"],
            "zero_matched": r["zero_matched"],
            "total": r["cand_total"],
            "zero_full": r["zero_full"],
            "zero_worse": r["zero_worse"],
        }
        for r in per_seed
    ]

    ROOT.mkdir(parents=True, exist_ok=True)
    save_csv(ROOT / "per_seed.csv", per_seed)
    save_csv(ROOT / "summary_new5.csv", new5)
    save_csv(ROOT / "summary_all8.csv", all8)
    save_csv(ROOT / "zero_depth_sens.csv", zero_rows)
    provenance = {
        "created_at": datetime.now().astimezone().isoformat(),
        "groups": list(GROUPS),
        "seeds_old": list(SEEDS_OLD),
        "seeds_new": list(SEEDS_NEW),
        "data_sha256": {part: dataset_hash(part) for part in TEST_COUNTS},
        "baseline_summary": str(BASELINE_SUMMARY),
        "baseline_summary_md5": md5(BASELINE_SUMMARY),
        "code_md5": {
            name: md5(REPO / name)
            for name in (
                "train_a10.py",
                "eval_a10.py",
                "zero_a10.py",
                "run_a10_queue.py",
                "collect_a10.py",
                "a03_fusion.py",
                "a06_rggate.py",
                "train_a03.py",
                "train_a06.py",
                "test_all.py",
            )
            if (REPO / name).is_file()
        },
        "checks": "candidate/baseline full hits; zero depth allows misses and records matched counts",
    }
    (ROOT / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print_table(new5, "A10 新 5 种子 (seed 3~7, last.pt)")
    print_table(all8, "A10 合并 8 种子 (seed 0~7, last.pt)")
    print(f"\n写入 {ROOT}：per_seed.csv / summary_new5.csv / summary_all8.csv / zero_depth_sens.csv")


if __name__ == "__main__":
    main()
