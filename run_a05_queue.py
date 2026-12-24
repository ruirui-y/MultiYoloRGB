"""A05 训练/评测队列。每项独立子进程，默认 3 并发，可重复执行（已完成项跳过）。"""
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

import a05_common as common

REPO = common.REPO
LOG_ROOT = common.TRAIN_ROOT / "logs"
PROGRESS = common.TRAIN_ROOT / "progress.jsonl"
LOCK = threading.Lock()
ZERO_GROUPS = {
    "p3_v11_hand", "p3_v11_abd", "early_v8_hand", "early_v8_abd",
}


def now():
    return datetime.now().astimezone().isoformat()


def event(**row):
    with LOCK:
        LOG_ROOT.mkdir(parents=True, exist_ok=True)
        with PROGRESS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps(row, ensure_ascii=False), flush=True)


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def eval_done(group_id: str, seed: int, zero: bool) -> bool:
    dest = common.training_dir(group_id, seed) / ("zero_test" if zero else "test")
    if not dest.exists():
        return False
    summary = dest / "summary.csv"
    config = dest / "run_config.json"
    if not summary.is_file() or not config.is_file():
        raise RuntimeError(f"评测目录不完整，拒绝覆盖：{dest}")
    rows = read_csv(summary)
    expected_models = ["last"] if zero else ["best", "last"]
    if [r["model"] for r in rows] != expected_models:
        raise RuntimeError(f"评测目录内容不完整或来源不明：{dest}")
    cfg = json.loads(config.read_text(encoding="utf-8"))
    _, _, part = common.parts(group_id)
    if int(cfg.get("total_images", -1)) != common.DATA[part][3]["test"]:
        raise RuntimeError(f"评测目录帧数不符：{dest}")
    for row in rows:
        if int(row["matched"]) != int(row["total"]):
            raise RuntimeError(f"评测目录未满命中：{dest} {row['model']}")
    return True


def run_cmd(cmd, log):
    with log.open("a", encoding="utf-8") as fh:
        fh.write("\n[%s] %s\n" % (now(), subprocess.list2cmdline(cmd)))
        fh.flush()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        return subprocess.run(cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT,
                              env=env, check=False).returncode


def job(group_id: str, seed: int):
    log = LOG_ROOT / f"{group_id}_s{seed}.log"
    started = time.monotonic()
    trained = (common.training_dir(group_id, seed) / "trained.json").is_file()
    event(action="start", group=group_id, group_label=common.label(group_id), seed=seed,
          trained=trained, log=str(log), at=now())
    if not trained:
        if common.training_dir(group_id, seed).exists():
            raise RuntimeError(f"训练目录存在但无 trained.json：{common.training_dir(group_id, seed)}")
        rc = run_cmd([sys.executable, "-u", str(REPO / "train_a05.py"), group_id, str(seed)], log)
        if rc != 0:
            raise RuntimeError(f"train failed rc={rc}: {group_id} s{seed} log={log}")
    if not eval_done(group_id, seed, False):
        rc = run_cmd([sys.executable, "-u", str(REPO / "eval_a05.py"), group_id, str(seed)], log)
        if rc != 0:
            raise RuntimeError(f"eval failed rc={rc}: {group_id} s{seed} log={log}")
    if group_id in ZERO_GROUPS and not eval_done(group_id, seed, True):
        rc = run_cmd([sys.executable, "-u", str(REPO / "eval_a05.py"), group_id, str(seed), "--zero"], log)
        if rc != 0:
            raise RuntimeError(f"zero eval failed rc={rc}: {group_id} s{seed} log={log}")
    event(action="done", group=group_id, group_label=common.label(group_id), seed=seed,
          seconds=round(time.monotonic() - started, 1), at=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--groups", nargs="*", default=list(common.GROUPS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(common.SEEDS_NEW))
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    for group in args.groups:
        if group not in common.GROUPS:
            raise SystemExit(f"unknown group: {group}")
    for seed in args.seeds:
        if seed not in common.SEEDS_NEW:
            raise SystemExit(f"unknown seed: {seed}")
    tasks = [(g, s) for g in args.groups for s in args.seeds]
    if args.plan_only:
        for g, s in tasks:
            print(g, s)
        return
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, g, s): (g, s) for g, s in tasks}
        for future in as_completed(futures):
            g, s = futures[future]
            try:
                future.result()
            except Exception as exc:  # keep running other jobs; report all at end
                failures.append((g, s, repr(exc)))
                event(action="failed", group=g, seed=s, error=repr(exc), at=now())
                print(f"FAILED {g} s{s}: {exc}", flush=True)
    if failures:
        print(f"FAILED {len(failures)}/{len(tasks)}", flush=True)
        for item in failures:
            print(item, flush=True)
        raise SystemExit(1)
    print(f"A05 QUEUE DONE {len(tasks)} jobs", flush=True)


if __name__ == "__main__":
    main()
