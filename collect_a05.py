"""汇总 A05 双骨干 8 种子表：per_image / summary / pairs / zero_depth_sens。

只读既有 A02/A04 测试读取与 A05 新产物。所有缺失、不满命中或口径不一致直接报错，
不生成带缺口的漂亮表。
"""
from __future__ import annotations

import json
import math
import statistics
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

import a05_common as c

CANDIDATES = {
    "p3_v11_hand": "early_v11_hand",
    "p3_v11_abd": "early_v11_abd",
    "early_v8_hand": "native_v8_hand",
    "early_v8_abd": "native_v8_abd",
}
ROLE_GROUPS = {
    "p3_v11_hand": {"native_rgbd": "early_v11_hand", "rgb": "rgb_v11_hand", "gray4": "gray4_v11_hand"},
    "p3_v11_abd": {"native_rgbd": "early_v11_abd", "rgb": "rgb_v11_abd", "gray4": "gray4_v11_abd"},
    "early_v8_hand": {"native_rgbd": "native_v8_hand", "rgb": "rgb_v8_hand", "gray4": "gray4_v8_hand"},
    "early_v8_abd": {"native_rgbd": "native_v8_abd", "rgb": "rgb_v8_abd", "gray4": "gray4_v8_abd"},
}
ZERO_GROUPS = tuple(CANDIDATES)


def read_csv(path: Path):
    return c.read_csv(path)


def parse_bool(value):
    return str(value).strip().lower() == "true"


def summary_rows():
    rows = []
    per_seed = {}
    for group_id in c.GROUPS:
        mode, net, part = c.parts(group_id)
        expected = c.DATA[part][3]["test"]
        for seed in c.SEEDS_ALL:
            d = c.eval_dir(group_id, seed)
            old = seed in c.SEEDS_OLD
            stage = ("A02" if mode == "native" else "A04") if old else "A05"
            sm = d / "summary.csv"
            cfg = d / "run_config.json"
            if not sm.is_file() or not cfg.is_file():
                raise FileNotFoundError(f"缺评测产物：{group_id} s{seed} {d}")
            config = json.loads(cfg.read_text(encoding="utf-8"))
            if (config.get("split") != "test" or config.get("dataset_root") != str(c.DATA[part][0])
                    or float(config.get("conf", -1)) != 0.05 or float(config.get("match_iou", -1)) != 0.5
                    or int(config.get("imgsz", -1)) != 640 or int(config.get("total_images", -1)) != expected):
                raise ValueError(f"评测配置不一致：{d} {config}")
            summary = read_csv(sm)
            names = [r["model"] for r in summary]
            expected_names = ["last"] if old else ["best", "last"]
            if names != expected_names:
                raise ValueError(f"模型清单不符：{d} {names}")
            pim = read_csv(d / "per_image.csv")
            if len(pim) != expected:
                raise ValueError(f"per_image 行数 {len(pim)} != {expected}: {d}")
            for kind in names:
                row = next(r for r in summary if r["model"] == kind)
                matched, total = int(row["matched"]), int(row["total"])
                c.assert_full_hits(group_id, seed, kind, matched, total)
                vals = []
                for pr in pim:
                    if parse_bool(pr.get(f"{kind}_matched", False)):
                        vals.append(float(pr[f"{kind}_nme"]))
                if len(vals) != expected:
                    raise ValueError(f"逐图命中 {len(vals)} != {expected}: {d} {kind}")
                mean_img = statistics.mean(vals)
                nme = float(row["nme"])
                if abs(mean_img - nme) > 1e-8:
                    raise ValueError(f"summary nme 与逐图均值不符：{d} {kind} {nme} vs {mean_img}")
                if seed in c.SEEDS_OLD:
                    weights = ""
                    if mode == "native":
                        p = c.REPO / "runs/a02_train" / f"a02_{part}_{net}_rgbd_s{seed}" / "weights" / f"{kind}.pt"
                    else:
                        p = c.REPO / "runs/a04" / group_id / f"s{seed}" / "train" / "weights" / f"{kind}.pt"
                    if p.is_file():
                        weights = str(p)
                else:
                    w = c.weights(group_id, seed, kind)
                    if not w.is_file():
                        raise FileNotFoundError(w)
                    weights = str(w)
                out = {
                    "stage": stage, "group_id": group_id, "group": c.label(group_id),
                    "mode": mode, "backbone": net, "part": part, "seed": seed, "kind": kind,
                    "nme": f"{nme:.9f}", "matched": matched, "total": total,
                    "hits_full": matched == total == expected, "weights": weights,
                    "eval_dir": str(d),
                }
                rows.append(out)
                per_seed[(group_id, seed, kind)] = nme
                for pr in pim:
                    rec = {
                        "stage": stage, "group_id": group_id, "group": c.label(group_id),
                        "mode": mode, "backbone": net, "part": part, "seed": seed, "kind": kind,
                        "model": kind, "image": pr["image"],
                        "matched": parse_bool(pr.get(f"{kind}_matched", False)),
                        "iou": pr.get(f"{kind}_iou", ""),
                        "nme": pr.get(f"{kind}_nme", ""),
                    }
                    for j in range(7):
                        key = f"{kind}_k{j}_px"
                        if key in pr:
                            rec[f"k{j}_px"] = pr[key]
                    rows_per_image.append(rec)
    return rows, per_seed


def paired_stats(cand, base, seeds, kind, per_seed):
    av = np.array([per_seed[(cand, s, kind)] for s in seeds], dtype=float)
    bv = np.array([per_seed[(base, s, kind)] for s in seeds], dtype=float)
    d = av - bv
    n = len(seeds)
    wins = int(np.sum(av < bv))
    out = {
        "n_seeds": n, "cand_mean": float(av.mean()), "cand_std": float(av.std(ddof=1)) if n > 1 else float("nan"),
        "base_mean": float(bv.mean()), "base_std": float(bv.std(ddof=1)) if n > 1 else float("nan"),
        "delta_pct": float((av.mean() / bv.mean() - 1.0) * 100.0),
        "wins": wins, "wins_str": f"{wins}/{n}",
        "seed_deltas_pct": ";".join(f"{x:.6f}" for x in (av / bv - 1.0) * 100.0),
    }
    try:
        tt = stats.ttest_rel(av, bv)
        out["t_stat"] = float(tt.statistic)
        out["p_t"] = float(tt.pvalue)
    except Exception as exc:
        out["t_stat"] = ""
        out["p_t"] = ""
        out["t_error"] = repr(exc)
    try:
        if np.all(d == 0):
            out["wilcoxon_stat"] = 0.0
            out["p_wilcoxon"] = 1.0
            out["wilcoxon_note"] = "all_equal"
        else:
            ww = stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided", method="auto")
            out["wilcoxon_stat"] = float(ww.statistic)
            out["p_wilcoxon"] = float(ww.pvalue)
            out["wilcoxon_note"] = "scipy_auto"
    except Exception as exc:
        out["wilcoxon_stat"] = ""
        out["p_wilcoxon"] = ""
        out["wilcoxon_note"] = repr(exc)
    return out


def per_image_compare(cand, base, seeds, kind, image_map):
    cw = cl = ct = 0
    for s in seeds:
        a = image_map.get((cand, s, kind), {})
        b = image_map.get((base, s, kind), {})
        for image in sorted(set(a) & set(b)):
            am, ao = a[image]
            bm, bo = b[image]
            if not (am and bm):
                continue
            an, bn = float(ao), float(bo)
            if an < bn:
                cw += 1
            elif an > bn:
                cl += 1
            else:
                ct += 1
    total = cw + cl + ct
    return {
        "image_wins": cw, "image_losses": cl, "image_ties": ct,
        "image_total": total, "image_win_pct": (cw / total * 100.0) if total else float("nan"),
        "image_wins_per_loss": (cw / cl) if cl else ("inf" if cw else "NA"),
        "image_win_loss_text": f"{cw}:{cl}",
    }


def add_window_rows(pair_rows, per_seed, image_map):
    for cand, native_ref in CANDIDATES.items():
        part = c.parts(cand)[2]
        refs = ROLE_GROUPS[cand]
        for window, seeds, kinds in (("old3", c.SEEDS_OLD, ("last",)),
                                     ("new5", c.SEEDS_NEW, ("last", "best")),
                                     ("all8", c.SEEDS_ALL, ("last",))):
            for kind in kinds:
                for role, base in refs.items():
                    st = paired_stats(cand, base, seeds, kind, per_seed)
                    pi = per_image_compare(cand, base, seeds, kind, image_map)
                    row = {
                        "window": window, "kind": kind, "candidate_group_id": cand,
                        "candidate": c.label(cand), "baseline_group_id": base,
                        "baseline": c.label(base), "part": part,
                        "reference_role": role, "backbone": c.parts(cand)[1],
                    }
                    row.update(st)
                    row.update(pi)
                    pair_rows.append(row)


def build_stats(pair_rows):
    rows = []
    for r in pair_rows:
        if r["kind"] != "last":
            continue
        rows.append({
            "window": r["window"], "kind": r["kind"], "candidate": r["candidate"],
            "baseline": r["baseline"], "reference_role": r["reference_role"], "part": r["part"],
            "n_seeds": r["n_seeds"], "cand_mean": f"{r['cand_mean']:.9f}",
            "cand_std": f"{r['cand_std']:.9f}", "base_mean": f"{r['base_mean']:.9f}",
            "base_std": f"{r['base_std']:.9f}", "delta_pct":
            f"{r['delta_pct']:.4f}", "wins": r["wins_str"], "p_t": r["p_t"], "p_wilcoxon": r["p_wilcoxon"],
        })
    return rows


def zero_rows():
    rows = []
    for group_id in ZERO_GROUPS:
        mode, net, part = c.parts(group_id)
        expected = c.DATA[part][3]["test"]
        for seed in c.SEEDS_NEW:
            normal = c.test_dir(group_id, seed) / "summary.csv"
            zero = c.training_dir(group_id, seed) / "zero_test" / "summary.csv"
            if not normal.is_file() or not zero.is_file():
                raise FileNotFoundError(f"缺零深度产物：{group_id} s{seed}")
            nr = {r["model"]: r for r in read_csv(normal)}
            zr = {r["model"]: r for r in read_csv(zero)}
            if "last" not in nr or list(zr) != ["last"]:
                raise ValueError(f"零深度评测模型不符：{group_id} s{seed}")
            orig, z = float(nr["last"]["nme"]), float(zr["last"]["nme"])
            om, ot = int(nr["last"]["matched"]), int(nr["last"]["total"])
            zm, zt = int(zr["last"]["matched"]), int(zr["last"]["total"])
            if om != expected or zm != expected or ot != expected or zt != expected:
                raise ValueError(f"零深度未满命中：{group_id} s{seed} {om}/{ot} {zm}/{zt}")
            rows.append({
                "group_id": group_id, "group": c.label(group_id), "mode": mode, "backbone": net,
                "part": part, "seed": seed, "kind": "last",
                "orig_nme": f"{orig:.9f}", "zero_nme": f"{z:.9f}",
                "delta_pct": f"{(z / orig - 1.0) * 100.0:.6f}",
                "orig_matched": om, "orig_total": ot, "zero_matched": zm, "zero_total": zt,
                "both_full_hits": (om == zm == ot == zt == expected),
                "normal_dir": str(c.test_dir(group_id, seed)),
                "zero_dir": str(c.training_dir(group_id, seed) / "zero_test"),
            })
    return rows


def zero_summary(rows):
    out = []
    for group_id in ZERO_GROUPS:
        rs = [r for r in rows if r["group_id"] == group_id]
        o = np.array([float(r["orig_nme"]) for r in rs])
        z = np.array([float(r["zero_nme"]) for r in rs])
        out.append({
            "group_id": group_id, "group": c.label(group_id), "mode": c.parts(group_id)[0],
            "backbone": c.parts(group_id)[1], "part": c.parts(group_id)[2],
            "n_seeds": len(rs), "orig_mean": f"{o.mean():.9f}",
            "orig_std": f"{o.std(ddof=1):.9f}", "zero_mean": f"{z.mean():.9f}",
            "zero_std": f"{z.std(ddof=1):.9f}",
            "delta_mean_pct": f"{(z.mean() / o.mean() - 1.0) * 100.0:.6f}",
            "worse_seeds": f"{int(np.sum(z > o))}/{len(rs)}",
            "better_seeds": f"{int(np.sum(z < o))}/{len(rs)}",
        })
    return out


rows_per_image = []
def main():
    global rows_per_image
    rows_per_image = []
    if not c.GROUPS or len(set(c.GROUPS)) != 16:
        raise RuntimeError("组表损坏")
    summary, per_seed = summary_rows()
    image_map = {}
    for rec in rows_per_image:
        image_map.setdefault((rec["group_id"], rec["seed"], rec["kind"]), {})[rec["image"]] = (
            rec["matched"], rec["nme"])
    pairs = []
    add_window_rows(pairs, per_seed, image_map)
    stats_rows = build_stats(pairs)
    z = zero_rows()
    zs = zero_summary(z)
    out = c.CONFIRM_ROOT
    out.mkdir(parents=True, exist_ok=True)
    c.save_csv(out / "per_image.csv", rows_per_image)
    c.save_csv(out / "summary.csv", summary)
    c.save_csv(out / "pairs.csv", pairs)
    c.save_csv(out / "summary_stats.csv", stats_rows)
    c.save_csv(out / "zero_depth_sens.csv", z)
    c.save_csv(out / "zero_depth_summary.csv", zs)
    provenance = {
        "created_at": datetime.now().astimezone().isoformat(),
        "groups": list(c.GROUPS), "seeds_old": list(c.SEEDS_OLD), "seeds_new": list(c.SEEDS_NEW),
        "summary_rows": len(summary), "per_image_rows": len(rows_per_image),
        "pair_rows": len(pairs), "zero_rows": len(z),
        "data_sha256": {part: c.dataset_hash(part) for part in c.DATA},
        "code_md5": {name: c.md5(c.REPO / name) for name in (
            "a05_common.py", "train_a05.py", "eval_a05.py", "run_a05_queue.py",
            "collect_a05.py", "test_a05_units.py", "a04_fusion.py", "a03_fusion.py",
            "train_a04.py", "train_a03.py", "collect_a021.py", "test_all.py")},
        "checks": "all seed/kind full hits; old seeds diagnostic last only; new seeds best+last",
    }
    (out / "provenance.json").write_text(json.dumps(provenance, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"A05 collect ok: {len(summary)} summary rows, {len(rows_per_image)} per-image rows, "
          f"{len(pairs)} pair rows, {len(z)} zero rows -> {out}", flush=True)


if __name__ == "__main__":
    main()
