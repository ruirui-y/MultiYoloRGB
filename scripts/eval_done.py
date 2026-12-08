"""把「已经训完但还没评测」的实验补上评测，并写一份总汇总。

为什么单独一个脚本：run_r2.py 的评测阶段只在它自己那次运行里跑，
一旦中途被 kill（比如训练阶段就退出了），训完的模型就留在那儿没人评。
这个脚本不训练，只做两件事：

    1. 扫所有阶段的所有实验，凡是 best.pt 在、又还没有 summary.csv 的，补评测
    2. 把所有评测结果汇总成一份 runs/r2_eval/all_runs.csv

用法：
    .venv/Scripts/python.exe scripts/eval_done.py              # 补评测 + 汇总
    .venv/Scripts/python.exe scripts/eval_done.py --jobs 2     # 两路并行评测
    .venv/Scripts/python.exe scripts/eval_done.py --report     # 只汇总，不评测
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import run_r2 as R                                                    # noqa: E402

ALL_STAGES = ("base", "dataset", "fusion", "surgery", "probe")


def jobs_of(stage):
    """某个阶段要跑的任务列表。手术、探针阶段的任务来源与别的阶段不同。"""
    if stage == "surgery":
        return R.build_surgery_jobs()
    if stage == "probe":
        return R.build_probe_jobs()
    return R.build_jobs(stage)


def best_of(name: str):
    """训练产物里的 best.pt；没有就返回 None。

    注意：ultralytics 每存一次新最好成绩就写一次 best.pt，
    所以训练到一半被杀掉也会留下 best.pt。必须同时看日志里有没有完成标记，
    否则会把半成品当成品拿去评测（本会话就踩过一次：c5_26_s1 的成绩被半成品覆盖）。
    """
    p = R.TRAIN_OUTPUT / name / "weights" / "best.pt"
    if not p.is_file():
        return None
    log = R.TRAIN_PROJECT / f"{name}.log"
    if not log.is_file():
        return None
    if "训练完成，结果目录" not in log.read_text(encoding="utf-8", errors="replace"):
        return None
    return p


def eval_done(name: str) -> bool:
    """这个实验已经有评测结果了吗。"""
    return (R.EVAL_ROOT / name / "summary.csv").is_file()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=2, help="并行几路评测")
    ap.add_argument("--only-stage", default=None, choices=ALL_STAGES)
    ap.add_argument("--report", action="store_true", help="只汇总，不评测")
    args = ap.parse_args()

    stages = (args.only_stage,) if args.only_stage else ALL_STAGES
    jobs = []
    seen = set()
    for stage in stages:
        for job in jobs_of(stage):
            if job["name"] in seen:
                continue
            seen.add(job["name"])
            jobs.append(job)

    print("=" * 78)
    print(f"共 {len(jobs)} 个实验")
    todo = []
    for job in jobs:
        best = best_of(job["name"])
        state = ("已评测" if eval_done(job["name"]) else
                 "待评测" if best else "没训完")
        print(f"  {job['name']:<14} {state}")
        if best and not eval_done(job["name"]) and not args.report:
            todo.append((job, best))
    print("=" * 78, flush=True)

    if todo:
        print(f"要补评测 {len(todo)} 个，并行 {args.jobs} 路", flush=True)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futures = {pool.submit(R.run_eval, j, b): j["name"] for j, b in todo}
            for fut in as_completed(futures):
                name, row, err = fut.result()
                if err:
                    print(f"[评测] {name:<14} 失败  {err}", flush=True)
                else:
                    print(f"[评测] {name:<14} NME {row['nme']}  命中 {row['matched']}/{row['total']}  "
                          f"{row.get('avg_ms','')} ms", flush=True)

    # 汇总所有评测结果
    rows = []
    for job in jobs:
        summary = R.EVAL_ROOT / job["name"] / "summary.csv"
        if not summary.is_file():
            continue
        with open(summary, encoding="utf-8-sig") as handle:
            data = list(csv.DictReader(handle))
        if not data:
            continue
        row = data[0]
        rows.append({
            "experiment": job["name"],
            "model": job["model"],
            "seed": job["seed"],
            "dataset": job["dataset"],
            "dataset_dir": R.DATASETS[job["dataset"]],
            "nme": row.get("nme", ""),
            "hit": row.get("matched", ""),
            "total": row.get("total", ""),
            "avg_ms": row.get("avg_ms", ""),
        })

    out = R.EVAL_ROOT / "all_runs.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "experiment", "model", "seed", "dataset", "dataset_dir",
            "nme", "hit", "total", "avg_ms"])
        writer.writeheader()
        writer.writerows(rows)

    print("=" * 78)
    print(f"汇总 {len(rows)} 条 → {out}")

    # 再按阶段各写一份。出图脚本读的是 runs_<stage>.csv，缺一份那一阶段的图就画不出来。
    for stage in stages:
        codes = R.STAGE_CODES.get(stage, [])
        if stage == "base":
            picked = [r for r in rows if r["dataset"] == "D0"
                      and r["experiment"].startswith("base_")]
        elif stage == "surgery":
            # 手术阶段的实验名是 s5_26_s0 / s6_26_s1，数据也是 D0，
            # 所以不能按 dataset 分，只能按名字前缀分。
            picked = [r for r in rows
                      if r["experiment"].split("_")[0] in ("s5", "s6")]
        elif stage == "probe":
            # 探针 R3 用的数据集代号是 D0（和基准同一批图，只是走了 3 通道），
            # 只能按名字前缀分，不能按 dataset。
            picked = [r for r in rows
                      if r["experiment"].split("_")[0] in ("r3", "p176", "e120")]
        else:
            picked = [r for r in rows if r["dataset"] in codes]
        if not picked:
            continue
        stage_out = R.EVAL_ROOT / f"runs_{stage}.csv"
        with open(stage_out, "w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=[
                "experiment", "model", "seed", "dataset", "nme", "hit", "avg_ms", "error"])
            writer.writeheader()
            for row in picked:
                writer.writerow({
                    "experiment": row["experiment"], "model": row["model"],
                    "seed": row["seed"], "dataset": row["dataset"],
                    "nme": row["nme"], "hit": row["hit"],
                    "avg_ms": row["avg_ms"], "error": ""})
        print(f"  阶段 {stage:<8} {len(picked)} 条 → {stage_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
