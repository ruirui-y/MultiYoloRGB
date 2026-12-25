"""A10 训练队列：2 组 × seed 3~7（训练→正常评测→零深度评测），随后补旧 A03 all_v11 手背 seed0~2 的零深度评测。"""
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

from train_a10 import GROUPS, REPO, ROOT, SEEDS_NEW, TEST_COUNTS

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


def read_csv(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def folder(group: str, seed: int) -> Path:
    return ROOT / group / f"s{seed}"


def old_zero_folder(seed: int) -> Path:
    return ROOT / "old_zero" / "all_v11_hand" / f"s{seed}"


def check_eval(dest: Path, part: str, kinds) -> bool:
    if not dest.exists():
        return False
    required = [dest / "summary.csv", dest / "run_config.json", dest / "per_image.csv"]
    if not all(p.is_file() for p in required):
        raise RuntimeError(f"评测目录不完整，拒绝覆盖：{dest}")
    rows = read_csv(required[0])
    if [row["model"] for row in rows] != list(kinds):
        raise RuntimeError(f"评测目录模型清单不符：{dest}")
    expected = TEST_COUNTS[part]
    cfg = json.loads((dest / "run_config.json").read_text(encoding="utf-8"))
    if (
        cfg.get("split") != "test"
        or int(cfg.get("total_images", -1)) != expected
        or float(cfg.get("conf", -1)) != 0.05
        or float(cfg.get("match_iou", -1)) != 0.50
        or int(cfg.get("imgsz", -1)) != 640
    ):
        raise RuntimeError(f"评测目录口径不符：{dest} {cfg}")
    for row in rows:
        if int(row["total"]) != expected:
            raise RuntimeError(f"评测目录总帧数不符：{dest} {row}")
    return True


def eval_done(group: str, seed: int) -> bool:
    part = group.rsplit("_", 1)[-1]
    return check_eval(folder(group, seed) / "eval", part, ("best", "last"))


def zero_done(group: str, seed: int) -> bool:
    part = group.rsplit("_", 1)[-1]
    return check_eval(folder(group, seed) / "zero_eval", part, ("last",))


def old_zero_done(seed: int) -> bool:
    return check_eval(old_zero_folder(seed), "hand", ("last",))


def run_cmd(cmd, log: Path):
    with log.open("a", encoding="utf-8") as fh:
        fh.write("\n[%s] %s\n" % (now(), subprocess.list2cmdline(cmd)))
        fh.flush()
        env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
        return subprocess.run(
            cmd, cwd=REPO, stdout=fh, stderr=subprocess.STDOUT, env=env, check=False
        ).returncode


def job(group: str, seed: int):
    log = LOG_ROOT / f"{group}_s{seed}.log"
    started = time.monotonic()
    trained = (folder(group, seed) / "trained.json").is_file()
    event(action="start", group=group, seed=seed, trained=trained, log=str(log), at=now())
    if not trained:
        if folder(group, seed).exists():
            raise RuntimeError(f"训练目录存在但无 trained.json：{folder(group, seed)}")
        rc = run_cmd([sys.executable, "-u", str(REPO / "train_a10.py"), group, str(seed)], log)
        if rc != 0:
            raise RuntimeError(f"train failed rc={rc}: {group} s{seed} log={log}")
    if not eval_done(group, seed):
        rc = run_cmd([sys.executable, "-u", str(REPO / "eval_a10.py"), group, str(seed)], log)
        if rc != 0:
            raise RuntimeError(f"eval failed rc={rc}: {group} s{seed} log={log}")
    if not zero_done(group, seed):
        rc = run_cmd([sys.executable, "-u", str(REPO / "eval_a10.py"), group, str(seed), "--zero"], log)
        if rc != 0:
            raise RuntimeError(f"zero failed rc={rc}: {group} s{seed} log={log}")
    event(action="done", group=group, seed=seed, seconds=round(time.monotonic() - started, 1), at=now())


def job_old_zero(seed: int):
    log = LOG_ROOT / f"old_zero_all_v11_hand_s{seed}.log"
    started = time.monotonic()
    event(action="old_zero_start", group="all_v11_hand", seed=seed, at=now())
    if not old_zero_done(seed):
        rc = run_cmd(
            [sys.executable, "-u", str(REPO / "zero_a10.py"), "all_v11_hand", str(seed)], log
        )
        if rc != 0:
            raise RuntimeError(f"old zero failed rc={rc}: all_v11_hand s{seed} log={log}")
    event(action="old_zero_done", group="all_v11_hand", seed=seed, seconds=round(time.monotonic() - started, 1), at=now())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--groups", nargs="*", default=list(GROUPS))
    parser.add_argument("--seeds", nargs="*", type=int, default=list(SEEDS_NEW))
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--skip-old-zero", action="store_true")
    args = parser.parse_args()
    for group in args.groups:
        if group not in GROUPS:
            raise SystemExit(f"unknown group: {group}")
    for seed in args.seeds:
        if seed not in SEEDS_NEW:
            raise SystemExit(f"unknown seed: {seed}")
    tasks = [(g, s) for g in args.groups for s in args.seeds]
    if args.plan_only:
        for group, seed in tasks:
            print("train", group, seed)
        if not args.skip_old_zero:
            for seed in (0, 1, 2):
                print("old_zero", "all_v11_hand", seed)
        return
    LOG_ROOT.mkdir(parents=True, exist_ok=True)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(job, g, s): (g, s) for g, s in tasks}
        for future in as_completed(futures):
            group, seed = futures[future]
            try:
                future.result()
            except Exception as exc:
                failures.append((group, seed, repr(exc)))
                event(action="failed", group=group, seed=seed, error=repr(exc), at=now())
                print(f"FAILED {group} s{seed}: {exc}", flush=True)
    if not args.skip_old_zero:
        for seed in (0, 1, 2):
            try:
                job_old_zero(seed)
            except Exception as exc:
                failures.append(("all_v11_hand", seed, repr(exc)))
                event(action="old_zero_failed", group="all_v11_hand", seed=seed, error=repr(exc), at=now())
                print(f"FAILED old_zero s{seed}: {exc}", flush=True)
    if failures:
        print(f"FAILED {len(failures)}", flush=True)
        for item in failures:
            print(item, flush=True)
        raise SystemExit(1)
    print(f"A10 QUEUE DONE {len(tasks)} new jobs", flush=True)


if __name__ == "__main__":
    main()
