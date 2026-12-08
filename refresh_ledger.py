"""刷新台账：扫描所有评测目录，重建 all_runs.csv 与 summary_by_condition.csv。

纪律：所有 NME/命中/耗时来自各实验的 summary.csv；均值/标准差是对 CSV 里 3 个
seed 做的统计（不是手算编造）。model/seed/dataset 从实验名解析，dataset_dir 从
run_config.json 读。E120_soup 这类非 3-seed 单模型不进 by_condition 表。

用法：.venv/Scripts/python.exe refresh_ledger.py
"""
import csv, json, re, statistics, sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
EV = Path(__file__).resolve().parent / "runs" / "r2_eval"

# 实验名 → (model, seed, dataset_code)。dataset_code 只用于台账分组。
PATTERNS = [
    (r"^base_(v8|11|26)_s(\d)$", lambda m, s: (m, s, "D0")),
    (r"^(c1|c3|c4|c5|c6|d1)_26_s(\d)$", lambda c, s: ("26", s, c.upper())),
    (r"^(s5|s6)_26_s(\d)$", lambda c, s: ("26", s, c.upper())),
    (r"^r3_26_s(\d)$", lambda s: ("26", s, "R3")),
    (r"^p176_26_s(\d)$", lambda s: ("26", s, "P176")),
    (r"^e120_26_s(\d)$", lambda s: ("26", s, "E120")),
    (r"^e120_last_26_s(\d)$", lambda s: ("26", s, "E120_last")),
    (r"^e120_c5_26_s(\d)$", lambda s: ("26", s, "E120_C5")),
    (r"^e120_c5_last_26_s(\d)$", lambda s: ("26", s, "E120_C5_last")),
    (r"^e120_rgbhsv_26_s(\d)$", lambda s: ("26", s, "E120_RGBHSV")),
    (r"^e120_rgbhsv_last_26_s(\d)$", lambda s: ("26", s, "E120_RGBHSV_last")),
]

def parse(name):
    for pat, fn in PATTERNS:
        m = re.match(pat, name)
        if m:
            return fn(*m.groups())
    return None

def read_csv(p):
    with open(p, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))

# ---- 1. 重建 all_runs.csv ----
rows = []
for d in sorted(EV.iterdir()):
    if not d.is_dir():
        continue
    sm = d / "summary.csv"
    if not sm.is_file():
        continue
    parsed = parse(d.name)
    if parsed is None:
        continue
    model, seed, code = parsed
    data = read_csv(sm)
    if not data:
        continue
    r = data[0]
    ds_dir = ""
    cfg = d / "run_config.json"
    if cfg.is_file():
        try:
            ds_dir = json.load(open(cfg, encoding="utf-8-sig")).get("dataset_root", "")
        except Exception:
            pass
    rows.append({"experiment": d.name, "model": model, "seed": seed, "dataset": code,
                 "dataset_dir": ds_dir, "nme": r.get("nme", ""), "hit": r.get("matched", ""),
                 "total": r.get("total", ""), "avg_ms": r.get("avg_ms", "")})
rows.sort(key=lambda x: x["experiment"])
FIELDS = ["experiment", "model", "seed", "dataset", "dataset_dir", "nme", "hit", "total", "avg_ms"]
with (EV / "all_runs.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=FIELDS); w.writeheader(); w.writerows(rows)
print(f"all_runs.csv: {len(rows)} 条")

# ---- 2. 扩展 summary_by_condition.csv ----
LABELS = {
    "C1": "C1 滤波", "C3": "C3 填中位数", "C4": "C4 cv2.inpaint", "C5": "C5 融合（取长补短）",
    "C6": "C6 纯生成", "D0": "D0 原生 npy（基准）", "D1": "D1 缩窄 1200~1700",
    "E120": "E120 关早停跑满120轮（新尺子）", "E120_last": "E120 last.pt",
    "E120_C5": "E120_C5 融合（新尺子）", "E120_C5_last": "E120_C5 last.pt",
    "E120_RGBHSV": "E120_RGBHSV（RGB-only 色彩增强，已淘汰）", "E120_RGBHSV_last": "E120_RGBHSV last.pt",
    "S5": "S5 通道缩放（数学等价对照）", "S6": "S6 零门控支路", "R3": "R3 拿掉深度（3通道）",
    "P176": "P176 加数据（176帧）",
}
cond = {}
for r in rows:
    cond.setdefault(r["dataset"], []).append(r)

out = []
for code, items in sorted(cond.items()):
    if code in ("R3", "P176"):
        continue  # 探针单条件，保留但只在 all_runs 里
    nmes = [float(x["nme"]) for x in items]
    seeds = [int(x["seed"]) for x in items]
    hits = [x["hit"] for x in items]
    # D0 按 model 分组
    if code == "D0":
        by_model = {}
        for x in items:
            by_model.setdefault(x["model"], []).append(x)
        for model, sub in sorted(by_model.items()):
            if len(sub) < 3:
                continue
            ns = [float(x["nme"]) for x in sub]
            out.append({"condition": code, "label": LABELS.get(code, code), "model": model,
                        "seeds": len(sub), "mean": statistics.fmean(ns), "std": statistics.stdev(ns),
                        "min": min(ns), "max": max(ns),
                        "spread_pct": (max(ns) - min(ns)) / min(ns) * 100,
                        "per_seed": " / ".join(f"{x:.6f}" for x in ns),
                        "hits": ", ".join(x["hit"] for x in sub)})
        continue
    if len(nmes) < 3:
        continue
    out.append({"condition": code, "label": LABELS.get(code, code), "model": "26",
                "seeds": len(nmes), "mean": statistics.fmean(nmes), "std": statistics.stdev(nmes),
                "min": min(nmes), "max": max(nmes),
                "spread_pct": (max(nmes) - min(nmes)) / min(nmes) * 100,
                "per_seed": " / ".join(f"{x:.6f}" for x in nmes),
                "hits": ", ".join(hits)})
CFLAGS = ["condition", "label", "model", "seeds", "mean", "std", "min", "max", "spread_pct", "per_seed", "hits"]
def fmt(v):
    return f"{v:.6f}" if isinstance(v, float) else v
with (EV / "summary_by_condition.csv").open("w", encoding="utf-8", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=CFLAGS); w.writeheader()
    for r in out:
        w.writerow({k: fmt(v) for k, v in r.items()})
with (EV / "summary_by_condition.md").open("w", encoding="utf-8") as fh:
    fh.write("| 条件 | 做法 | 代 | seeds | 均值 | 标准差 | 最小 | 最大 | 跨度% | 逐 seed | 命中 |\n")
    fh.write("|---|---|---|---|---|---|---|---|---|---|---|\n")
    for r in out:
        fh.write(f"| {r['condition']} | {r['label']} | {r['model']} | {r['seeds']} | {r['mean']:.6f} | "
                 f"{r['std']:.6f} | {r['min']:.6f} | {r['max']:.6f} | {r['spread_pct']:.1f} | "
                 f"{r['per_seed']} | {r['hits']} |\n")
print(f"summary_by_condition.csv/md: {len(out)} 组")
for r in out:
    print(f"  {r['condition']:16} {r['model']:>3} mean={r['mean']:.6f} std={r['std']:.6f}")
