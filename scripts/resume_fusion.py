"""补跑 fusion 阶段失败的那些实验（新数据集首训必须串行，才能避开抢 cache）。

用法：
    .venv/Scripts/python.exe scripts/resume_fusion.py --jobs 1
    .venv/Scripts/python.exe scripts/resume_fusion.py --jobs 1 --only c6_26_s1

它只做一件事：把 fusion 阶段里「没有 best.pt 或没有完成标记」的实验找出来，
串行（或者按指定并发）重新跑一遍，跑完顺带评测。已有完成标记的直接跳过。
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

import run_r2 as R                                                    # noqa: E402


def done_marker(name: str) -> bool:
    """训练真的跑完了：best.pt 在，且日志里有完成标记。"""
    best = R.TRAIN_OUTPUT / name / "weights" / "best.pt"
    log = R.TRAIN_PROJECT / f"{name}.log"
    if not best.is_file() or not log.is_file():
        return False
    return "训练完成，结果目录" in log.read_text(encoding="utf-8", errors="replace")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="fusion", choices=["base", "dataset", "fusion", "all"])
    ap.add_argument("--jobs", type=int, default=1, help="并发数；新数据集首训建议 1")
    ap.add_argument("--only", nargs="*", default=None, help="只跑这几个实验名")
    args = ap.parse_args()

    jobs = R.build_jobs(args.stage)
    if args.only:
        jobs = [j for j in jobs if j["name"] in set(args.only)]
    todo = [j for j in jobs if not done_marker(j["name"])]

    print("=" * 78)
    print(f"阶段 {args.stage}   总共 {len(jobs)} 个实验   已完成 {len(jobs)-len(todo)}   待补 {len(todo)}")
    for j in todo:
        print(f"  {j['name']:<14} {j['model']:>2} 代  seed {j['seed']}  {R.DATASETS[j['dataset']]}")
    print("=" * 78, flush=True)
    if not todo:
        print("没有要补的")
        return 0

    ok = fail = 0
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {pool.submit(R.run_train, j, False): j for j in todo}
        for fut in as_completed(futures):
            name, okk, best, elapsed, err = fut.result()
            if okk:
                ok += 1
                print(f"[训练] {name:<14} OK  {elapsed/60:.1f} 分钟", flush=True)
                rname, row, eerr = R.run_eval(futures[fut], best)
                if eerr:
                    print(f"[评测] {name:<14} 失败  {eerr}", flush=True)
                else:
                    print(f"[评测] {name:<14} NME {row['nme']}  命中 {row['matched']}/{row['total']}",
                          flush=True)
            else:
                fail += 1
                print(f"[训练] {name:<14} 失败  {err}", flush=True)

    print("=" * 78)
    print(f"补跑完成：成功 {ok}，失败 {fail}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
