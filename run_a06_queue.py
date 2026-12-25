"""A06 RG-Gate 12 次训练队列：每组 3 seed，训练后评 best/last 与深度置零。"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

from a06_rggate import GROUPS
from collect_a021 import DATA, REPO, SEEDS

ROOT = REPO / "runs" / "a06_rggate"
LOG_ROOT = ROOT / "logs"
PROGRESS = ROOT / "progress.jsonl"
LOCK = threading.Lock()


def now():
    return datetime.now().astimezone().isoformat()


def event(**row):
    with LOCK:
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        with PROGRESS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def folder(group, seed):
    return ROOT / group / f"s{seed}"


def eval_done(group, seed, zero):
    dest = folder(group, seed) / ("zero_eval" if zero else "eval")
    if not dest.exists():
        return False
    summary = dest / "summary.csv"
    config = dest / "run_config.json"
    if not summary.is_file() or not config.is_file() or not (dest / "gate_stats.csv").is_file():
        raise RuntimeError(f"评测目录不完整，拒绝覆盖：{dest}")
    rows = read_csv(summary)
    expected_models = ["last"] if zero else ["best", "last"]
    if [r["model"] for r in rows] != expected_models:
        raise RuntimeError(f"评测目录模型清单不符：{dest}")
    _, _, part = group.split("_")
    expected = {"hand": 89, "abd": 20}[part]
    cfg = json.loads(config.read_text(encoding="utf-8"))
    if int(cfg.get("total_images", -1)) != expected or cfg.get("split") != "test":
        raise RuntimeError(f"评测目录口径不符：{dest}")
    for row in rows:
        if int(row["matched"]) != expected or int(row["total"]) != expected:
            raise RuntimeError(f"评测目录未满命中：{dest} {row['model']}")
    return True


def run_cmd(cmd, log):
    with log.open("a", encoding="utf-8") as fh:
        fh.write("\n[%s] %s\n" % (now(), subprocess.list2cmdline(cmd)))
        fh.flush()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        return subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT,
                              env=env, check=False).returncode


def job(group, seed):
    log = LOG_ROOT / f"{group}_s{seed}.log"
    started = time.monotonic()
    trained = (folder(group, seed) / "trained.json").is_file()
    event(action="start", group=group, seed=seed, trained=trained, log=str(log), at=now())
    if not trained:
        if folder(group, seed).exists():
            raise RuntimeError(f"训练目录存在但无 trained.json：{folder(group, seed)}")
        rc = run_cmd([sys.executable, "-u", str(REPO / "train_a06.py"), group, str(seed)], log)
        if rc != 0:
            raise RuntimeError(f"train failed rc={rc}: {group} s{seed} log={log}")
    if not eval_done(group, seed, False):
        rc = run_cmd([sys.executable, "-u", str(REPO / "eval_a06.py"), group, str(seed)], log)
        if rc != 0:
            raise RuntimeError(f"eval failed rc={rc}: {group} s{seed} log={log}")
    if not eval_done(group, seed, True):
        rc = run_cmd([sys.executable, "-u", str(REPO / "eval_a06.py"), group, str(seed), "--zero"], log)
        if rc != 0:
            raise RuntimeError(f"zero eval failed rc={rc}: {group} s{seed} log={log}")
    event(action="done", group=group, seed=seed, seconds=round(time.monotonic() - started, 1), at=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--groups", nargs="*", default=list(GROUPS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    for group in args.groups:
        if group not in GROUPS:
            raise SystemExit(f"unknown group: {group}")
    for seed in args.seeds:
        if seed not in SEEDS:
            raise SystemExit(f"unknown seed: {seed}")
    tasks = [(g, s) for g in args.groups for s in args.seeds]
    if args.plan_only:
        for group, seed in tasks:
            print(group, seed)
        return
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, g, s): (g, s) for g, s in tasks}
        for future in as_completed(futures):
            group, seed = futures[future]
            try:
                future.result()
            except Exception as exc:  # keep other jobs; report every failure
                failures.append((group, seed, repr(exc)))
                event(action="failed", group=group, seed=seed, error=repr(exc), at=now())
                print(f"FAILED {group} s{seed}: {exc}", flush=True)
    if failures:
        print(f"FAILED {len(failures)}/{len(tasks)}", flush=True)
        for item in failures:
            print(item, flush=True)
        raise SystemExit(1)
    print(f"A06 QUEUE DONE {len(tasks)} jobs", flush=True)


if __name__ == "__main__":
    main()
