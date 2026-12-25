"""A11 汇总：v8 RG-Gate 腹部 8 种子消融 + v11 手背 12 种子合并表。"""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from scipy import stats

from collect_a021 import REPO, read_csv
from train_a08 import dataset_hash, md5
from train_a11 import GROUPS, ROOT, SEEDS_BY_GROUP

BASELINE_SUMMARY = REPO / "runs" / "a05_confirm" / "summary.csv"
A03_ALL_ROOT = REPO / "runs" / "ch1_diag_test" / "raw" / "A03" / "all_v11_hand"
A06_RG_ROOT = REPO / "runs" / "a06_rggate" / "rggate_v8_abd"
A10_ROOT = REPO / "runs" / "a10_sprint"
ABL_GROUPS = (
    "rgb_v8_abd", "native_v8_abd", "rggate_v8_abd_nogate",
    "rggate_v8_abd_absdepth", "rggate_v8_abd",
)
V11_GROUPS = ("rgb_v11_hand", "early_v11_hand", "all_v11_hand")
EXPECTED = {"hand": 89, "abd": 20}
ALL12 = tuple(range(12))
ALL8 = tuple(range(8))


def save_csv(path: Path, rows, fieldnames=None):
    if not rows:
        raise RuntimeError(f"拒绝写入空表：{path}")
    cols = fieldnames or list(rows[0])
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _bool(value):
    return str(value).strip().lower() == "true"


def _full_hits(rows):
    return all(r["matched"] == r["total"] for r in rows)


def read_eval(dest: Path, expected: int, kinds=("best", "last")):
    """读取一次 test_all 评测，并核对口径、帧数和逐图均值。"""
    for name in ("summary.csv", "run_config.json", "per_image.csv"):
        if not (dest / name).is_file():
            raise FileNotFoundError(f"缺评测产物：{dest / name}")
    cfg = json.loads((dest / "run_config.json").read_text(encoding="utf-8"))
    if (
        cfg.get("split") != "test" or int(cfg.get("total_images", -1)) != expected
        or abs(float(cfg.get("conf", -1)) - 0.05) > 1e-12
        or abs(float(cfg.get("match_iou", -1)) - 0.50) > 1e-12
        or int(cfg.get("imgsz", -1)) != 640
    ):
        raise ValueError(f"评测口径不符：{dest} {cfg}")
    rows = read_csv(dest / "summary.csv")
    got = [r["model"] for r in rows]
    if got != list(kinds):
        raise ValueError(f"评测模型清单不符：{dest} {got} != {list(kinds)}")
    pim = read_csv(dest / "per_image.csv")
    if len(pim) != expected:
        raise ValueError(f"per_image 行数不符：{dest} {len(pim)} != {expected}")
    out = {}
    for row in rows:
        kind = row["model"]
        nme = float(row["nme"])
        matched, total = int(row["matched"]), int(row["total"])
        if total != expected:
            raise ValueError(f"总帧数不符：{dest} {kind} {total} != {expected}")
        vals = [
            float(p[f"{kind}_nme"])
            for p in pim
            if _bool(p.get(f"{kind}_matched", False))
        ]
        if len(vals) != matched:
            raise ValueError(f"命中数与逐图不符：{dest} {kind} {len(vals)} != {matched}")
        if vals and abs(mean(vals) - nme) > 1e-8:
            raise ValueError(f"summary 与逐图均值不符：{dest} {kind}")
        out[kind] = {
            "nme": nme, "matched": matched, "total": total,
            "full": matched == total, "eval_dir": str(dest),
        }
    return out


def load_a05_rows():
    out = {}
    for row in read_csv(BASELINE_SUMMARY):
        if row.get("kind") != "last":
            continue
        out[(row["group_id"], int(row["seed"]))] = {
            "nme": float(row["nme"]),
            "matched": int(row["matched"]),
            "total": int(row["total"]),
            "full": _bool(row.get("hits_full", row["matched"] == row["total"])),
            "eval_dir": row.get("eval_dir", ""),
        }
    return out


def _check_record(rec, expected, label):
    if rec["total"] != expected or rec["matched"] != expected or not rec["full"]:
        raise ValueError(f"{label} 未满命中：{rec}")
    return float(rec["nme"])


def _paired_stats(cand_rows, rgbd_rows, rgb_rows, rggate_rows=None):
    out = {
        "n_seeds": len(cand_rows),
        "cand_mean": float(np.mean(cand_rows)),
        "cand_std": float(np.std(cand_rows, ddof=1)),
        "rgbd_mean": float(np.mean(rgbd_rows)),
        "rgbd_std": float(np.std(rgbd_rows, ddof=1)),
        "rgb_mean": float(np.mean(rgb_rows)),
        "rgb_std": float(np.std(rgb_rows, ddof=1)),
        "delta_rgbd_pct": float((np.mean(cand_rows) / np.mean(rgbd_rows) - 1.0) * 100.0),
        "wins_rgbd": int(np.sum(np.array(cand_rows) < np.array(rgbd_rows))),
        "delta_rgb_pct": float((np.mean(cand_rows) / np.mean(rgb_rows) - 1.0) * 100.0),
        "wins_rgb": int(np.sum(np.array(cand_rows) < np.array(rgb_rows))),
    }
    for name, base in (("rgbd", rgbd_rows), ("rgb", rgb_rows)):
        try:
            out[f"p_{name}_t"] = float(stats.ttest_rel(cand_rows, base).pvalue)
        except Exception as exc:
            out[f"p_{name}_t"] = float("nan")
            out[f"p_{name}_t_error"] = repr(exc)
        try:
            out[f"p_{name}_wilcoxon"] = float(
                stats.wilcoxon(cand_rows, base, zero_method="wilcox",
                               alternative="two-sided").pvalue
            )
        except Exception as exc:
            out[f"p_{name}_wilcoxon"] = float("nan")
            out[f"p_{name}_wilcoxon_error"] = repr(exc)
    if rggate_rows is not None:
        out.update({
            "rggate_mean": float(np.mean(rggate_rows)),
            "rggate_std": float(np.std(rggate_rows, ddof=1)),
            "delta_rggate_pct": float((np.mean(cand_rows) / np.mean(rggate_rows) - 1.0) * 100.0),
            "wins_rggate": int(np.sum(np.array(cand_rows) < np.array(rggate_rows))),
        })
        try:
            out["p_rggate_t"] = float(stats.ttest_rel(cand_rows, rggate_rows).pvalue)
        except Exception as exc:
            out["p_rggate_t"] = float("nan")
            out["p_rggate_t_error"] = repr(exc)
    return out


def collect_ablation(a05):
    per_seed = []
    values = defaultdict(dict)
    full_flags = {}
    for seed in ALL8:
        rgbd_rec = a05.get(("native_v8_abd", seed))
        rgb_rec = a05.get(("rgb_v8_abd", seed))
        if rgbd_rec is None or rgb_rec is None:
            raise FileNotFoundError(f"A05 v8 腹部基线缺失 s{seed}")
        rgbd_nme = _check_record(rgbd_rec, 20, f"native_v8_abd s{seed}")
        rgb_nme = _check_record(rgb_rec, 20, f"rgb_v8_abd s{seed}")
        for group in ABL_GROUPS:
            if group in ("rgb_v8_abd", "native_v8_abd"):
                continue
            if group == "rggate_v8_abd":
                if seed <= 2:
                    rec = read_eval(A06_RG_ROOT / f"s{seed}" / "eval", 20)["last"]
                elif seed <= 7:
                    rec = read_eval(A10_ROOT / group / f"s{seed}" / "eval", 20)["last"]
                else:
                    raise ValueError("RG-Gate 最大 seed 为 7")
            else:
                rec = read_eval(ROOT / group / f"s{seed}" / "eval", 20)["last"]
            nme = _check_record(rec, 20, f"{group} s{seed}")
            values[group][seed] = nme
            full_flags[(group, seed)] = bool(rec["full"])
            per_seed.append({
                "group": group, "role": {
                    "rgb_v8_abd": "RGB", "native_v8_abd": "RGBD",
                    "rggate_v8_abd_nogate": "ablation_no_gate",
                    "rggate_v8_abd_absdepth": "ablation_abs_depth",
                    "rggate_v8_abd": "RG_Gate",
                }[group], "seed": seed, "nme": nme,
                "matched": rec["matched"], "total": rec["total"],
                "full": rec["full"], "eval_dir": rec["eval_dir"],
            })
        # 两个已有基线也写进逐 seed 表，表本身必须可审计。
        for group, nme, rec in (
            ("rgb_v8_abd", rgb_nme, rgb_rec),
            ("native_v8_abd", rgbd_nme, rgbd_rec),
        ):
            values[group][seed] = nme
            full_flags[(group, seed)] = bool(rec["full"])
            per_seed.append({
                "group": group, "role": "RGB" if group == "rgb_v8_abd" else "RGBD",
                "seed": seed, "nme": nme, "matched": rec["matched"],
                "total": rec["total"], "full": rec["full"],
                "eval_dir": rec["eval_dir"],
            })
    summary = []
    for group in ABL_GROUPS:
        cand = [values[group][s] for s in ALL8]
        rgbd = [values["native_v8_abd"][s] for s in ALL8]
        rgb = [values["rgb_v8_abd"][s] for s in ALL8]
        rg = [values["rggate_v8_abd"][s] for s in ALL8]
        row = {
            "group": group, "role": {
                "rgb_v8_abd": "RGB", "native_v8_abd": "RGBD",
                "rggate_v8_abd_nogate": "ablation_no_gate",
                "rggate_v8_abd_absdepth": "ablation_abs_depth",
                "rggate_v8_abd": "RG_Gate",
            }[group],
            "full_hit_seeds": int(sum(1 for s in ALL8 if full_flags[(group, s)])),
        }
        row.update(_paired_stats(cand, rgbd, rgb, rggate_rows=rg))
        row["all_20_hits"] = True
        summary.append(row)
    return per_seed, summary


def collect_v11(a05):
    per_seed = []
    values = defaultdict(dict)
    full_flags = {}
    for seed in ALL12:
        for group in V11_GROUPS:
            if seed <= 7:
                if group == "all_v11_hand":
                    if seed <= 2:
                        rec = read_eval(A03_ALL_ROOT / f"s{seed}", 89, kinds=("last",))["last"]
                    else:
                        rec = read_eval(A10_ROOT / group / f"s{seed}" / "eval", 89)["last"]
                else:
                    rec = a05.get((group, seed))
                    if rec is None:
                        raise FileNotFoundError(f"A05 基线缺失：{group} s{seed}")
            else:
                rec = read_eval(ROOT / group / f"s{seed}" / "eval", 89)["last"]
            nme = _check_record(rec, 89, f"{group} s{seed}")
            values[group][seed] = nme
            full_flags[(group, seed)] = bool(rec["full"])
            per_seed.append({
                "group": group, "role": {
                    "rgb_v11_hand": "RGB", "early_v11_hand": "RGBD",
                    "all_v11_hand": "A03_all",
                }[group],
                "seed": seed, "nme": nme, "matched": rec["matched"],
                "total": rec["total"], "full": rec["full"],
                "eval_dir": rec.get("eval_dir", ""),
            })
    summary = []
    for group in V11_GROUPS:
        cand = [values[group][s] for s in ALL12]
        rgbd = [values["early_v11_hand"][s] for s in ALL12]
        rgb = [values["rgb_v11_hand"][s] for s in ALL12]
        row = {
            "group": group, "role": {
                "rgb_v11_hand": "RGB", "early_v11_hand": "RGBD",
                "all_v11_hand": "A03_all",
            }[group],
            "n_seeds": 12,
            "full_hit_seeds": int(sum(1 for s in ALL12 if full_flags[(group, s)])),
            "all_89_hits": all(full_flags[(group, s)] for s in ALL12),
        }
        row.update(_paired_stats(cand, rgbd, rgb))
        summary.append(row)
    return per_seed, summary


def main():
    a05 = load_a05_rows()
    abl_per_seed, abl_summary = collect_ablation(a05)
    v11_per_seed, v11_summary = collect_v11(a05)
    ROOT.mkdir(parents=True, exist_ok=True)
    save_csv(ROOT / "ablation_abdom8_per_seed.csv", abl_per_seed)
    save_csv(ROOT / "ablation_abdom8_summary.csv", abl_summary)
    save_csv(ROOT / "v11_hand12_per_seed.csv", v11_per_seed)
    save_csv(ROOT / "v11_hand12_summary.csv", v11_summary)
    provenance = {
        "created_at": datetime.now().astimezone().isoformat(),
        "groups": list(GROUPS),
        "seeds": {g: list(SEEDS_BY_GROUP[g]) for g in GROUPS},
        "a05_baseline_summary": str(BASELINE_SUMMARY),
        "a05_baseline_summary_md5": md5(BASELINE_SUMMARY),
        "dataset_sha256": {p: dataset_hash(p) for p in EXPECTED},
        "a03_all_eval_root": str(A03_ALL_ROOT),
        "a06_rg_eval_root": str(A06_RG_ROOT),
        "a10_eval_root": str(A10_ROOT),
        "a11_root": str(ROOT),
        "checks": "all candidate/baseline rows must be full hits; t and Wilcoxon are paired over exactly the listed seeds",
    }
    (ROOT / "provenance.json").write_text(
        json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\nA11 v8 abdomen ablation (8 seeds, last.pt):")
    print("group | role | mean±std | ΔRGBD | wins | p_rgbd | ΔRGB | wins | p_rgb")
    for r in abl_summary:
        print(
            f"{r['group']} | {r['role']} | {r['cand_mean']:.9f}±{r['cand_std']:.9f} | "
            f"{r['delta_rgbd_pct']:+.3f}% | {r['wins_rgbd']}/8 | {r['p_rgbd_t']:.5g} | "
            f"{r['delta_rgb_pct']:+.3f}% | {r['wins_rgb']}/8 | {r['p_rgb_t']:.5g}"
        )
    print("\nA11 v11 hand 12 seeds (last.pt):")
    for r in v11_summary:
        print(
            f"{r['group']} | {r['role']} | {r['cand_mean']:.9f}±{r['cand_std']:.9f} | "
            f"ΔRGBD {r['delta_rgbd_pct']:+.3f}% (wins {r['wins_rgbd']}/12, "
            f"p_t {r['p_rgbd_t']:.5g}, p_w {r['p_rgbd_wilcoxon']:.5g}) | "
            f"ΔRGB {r['delta_rgb_pct']:+.3f}% (wins {r['wins_rgb']}/12, "
            f"p_t {r['p_rgb_t']:.5g}, p_w {r['p_rgb_wilcoxon']:.5g})"
        )
    print(f"\nCSV written under {ROOT}")


if __name__ == "__main__":
    main()
