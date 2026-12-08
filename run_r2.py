r"""第二轮手背实验的批量训练 + 批量评测。

一共 21 次训练：

    基准 D0    v8 / 11 / 26  ×  seed 0,1,2      9 次   hand_r2
    数据集方向  C1/C3/C4/D1   ×  seed 0,1,2     12 次   只跑 26

每次训练完立刻在「自己那个数据集」的 test split 上评测（跨人 89 帧）。
同一个变体的 train/val/test 用的是同一批图，只有第 4 通道不同，
所以每个模型都在自己训练时见过的深度处理方式下评测，这是公平的比法。

用法：
    python run_r2.py --stage base            # 只跑基准 9 次
    python run_r2.py --stage dataset         # 只跑数据集方向 12 次
    python run_r2.py --stage surgery         # 方向 2：S5/S6 各 3 seed，数据锁死 D0
    python run_r2.py --stage probe           # 探针：R3 纯 3 通道 / P176 加数据，各 3 seed
    python run_r2.py --stage base --jobs 3   # 并行 3 路

输出：
    runs\train_r2\<实验名>\                    训练日志与权重
    runs\r2_eval\<实验名>\summary.csv          单模型评测结果
    runs\r2_eval\all_runs.csv                  全部实验的汇总（自动追加）
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(r"H:\YJJ\Yolo_RGBD\MultiYoloRGB")
PY = REPO / ".venv" / "Scripts" / "python.exe"
DS_ROOT = Path(r"H:\YJJ\Yolo_RGBD\Resource\hand_back\datasets")
# ultralytics 的 runs_dir 全局指到采集端仓库下，--project 相对路径会拼在它后面，
# 所以训练产物实际落在 runner/runs/pose/runs/train_r2，不是这里
TRAIN_PROJECT = REPO / "runs" / "train_r2"
TRAIN_OUTPUT = (REPO.parent / "yolov8_rgbd_detection" / "runs" / "pose"
                / "runs" / "train_r2")
EVAL_ROOT = REPO / "runs" / "r2_eval"

# 三代 4 通道起点权重
WEIGHTS = {
    "v8": REPO.parent / "yolov8_rgbd_detection" / "YJJ_Pose_Scripts" / "weights" / "4ch" / "yolov8n-pose_4ch.pt",
    "11": REPO / "yolo11_4ch" / "yolo11n-pose_4ch.pt",
    "26": REPO / "yolo26_4ch" / "yolo26n-pose_4ch.pt",
}

# 三代 3 通道起点权重（R3 纯 RGB 探针用）
WEIGHTS_3CH = {
    "v8": REPO / "weights" / "yolov8n-pose.pt",
    "11": REPO / "weights" / "yolo11n-pose.pt",
    "26": REPO / "weights" / "yolo26n-pose.pt",
}

# 数据集方向候选：代号 -> 数据集目录名
DATASETS = {
    "D0": "hand_r2",             # 基准：原生 npy，洞留 0
    "C1": "hand_r2_filtered",    # 滤波
    "C3": "hand_r2_median",      # 洞里填中位数
    "C4": "hand_r2_inpaint",     # 洞里填 inpaint
    "D1": "hand_r2_d1",          # 缩窄 clip 区间 1200~1700
    "C6": "hand_r2_gen",         # 纯生成：整张图都用 26 生成的相对深度
    "C5": "hand_r2_fuse",        # 取长补短：洞外真实、洞里对齐后的生成深度
    "R3": "hand_r2",             # 纯 3 通道：整个第 4 通道不要了（探针：深度到底有没有用）
    "P176": "hand_r2_p176",      # val 那 30 张并进训练，146 -> 176 张（探针：数据量）
    "E120": "hand_r2",           # 关掉早停、统一跑满 120 轮（探针：早停选点是不是噪声源）
}

# 每个阶段跑哪些条件
STAGE_CODES = {
    "base": ["D0"],
    "dataset": ["C1", "C3", "C4", "D1"],
    "fusion": ["C6", "C5"],
    "all": ["C1", "C3", "C4", "D1", "C6", "C5"],
}

# 探针阶段：只回答两个"是不是白忙"的问题，都锁死 26 各 3 seed。
#  R3   —— 把第 4 通道整个拿掉，看深度到底有没有贡献（对照组里的对照组）
#  P176 —— val 那 30 张并进训练，看"数据集太小"是不是真瓶颈
PROBES = ["R3", "P176", "E120"]

# 单个条件的额外设定。不写就是「读 rgbd/ 的 yaml、4 通道、yolo26n_rgbd_4ch、patience 20」。
COND_OVERRIDE = {
    # R3 读 3 通道那套 yaml（rgb/data_rgb.yaml），起点换成官方 3 通道权重
    "R3": {"sub": "rgb", "channels": 3, "weights": WEIGHTS_3CH},
    # p176 把 val 并进训练之后，val 里那 30 张训练时全见过，早停已经挑不出好坏，
    # 必须关掉（patience = epochs 就是不早停），否则会在随便哪一轮停住。
    "P176": {"patience": 120},
    # E120：基准的 best.pt 就是最后一轮，而 fitness 与真实 NME 相关性只有 -0.20，
    # 三个 seed 又因为早停停在不同轮(57/71/78)。关掉早停、统一跑满，
    # 看能不能把种子波动压下去 —— 只改这一项，其余与 D0 完全相同。
    "E120": {"patience": 120},
}

# 方向 2（模型结构）的候选：代号 -> 传给 train_r2.py 的 --surgery 取值。
# 这两个都只在 D0 数据集上跑——数据集方向已经定案「什么都不修最好」，
# 改结构时必须锁住数据这一侧，才能保证两次实验只差一个变量。
SURGERIES = {
    "S5": "s5",   # 深度通道可学习缩放，对照组
    "S6": "s6",   # 零门控深度支路，真加参数
}


def build_jobs(stage):
    """按阶段列出要跑的训练任务。"""
    jobs = []
    if stage in ("base", "all"):
        for model in ("v8", "11", "26"):
            for seed in (0, 1, 2):
                jobs.append({
                    "name": f"base_{model}_s{seed}",
                    "model": model,
                    "seed": seed,
                    "dataset": "D0",
                })
    codes = STAGE_CODES.get(stage, [])
    if stage != "base":
        for code in codes:
            for seed in (0, 1, 2):
                jobs.append({
                    "name": f"{code.lower()}_26_s{seed}",
                    "model": "26",
                    "seed": seed,
                    "dataset": code,
                })
    return jobs


def build_surgery_jobs():
    """方向 2 的任务：S5/S6 各 3 个 seed，数据锁死 D0。"""
    jobs = []
    for code in SURGERIES:
        for seed in (0, 1, 2):
            jobs.append({
                "name": f"{code.lower()}_26_s{seed}",
                "model": "26",
                "seed": seed,
                "dataset": "D0",
                "surgery": SURGERIES[code],
            })
    return jobs


def run_train(job, reuse=False):
    """跑一次训练，返回 (实验名, 是否成功, 权重路径, 耗时秒, 错误)。

    reuse=True 时，若这个实验已经训完（best.pt 在），直接拿来用，不重训。
    上一轮因为 best.pt 找错目录而误判失败的，靠这个补跑。
    """
    name = job["name"]
    code = job["dataset"]
    override = COND_OVERRIDE.get(code, {})
    sub = override.get("sub", "rgbd")
    channels = override.get("channels", 4)
    weights_tab = override.get("weights", WEIGHTS)
    patience = override.get("patience", 20)
    yaml_name = "data_rgb.yaml" if sub == "rgb" else "data_rgbd.yaml"
    ds_yaml = DS_ROOT / DATASETS[code] / sub / yaml_name
    if not ds_yaml.is_file():
        return name, False, None, 0.0, f"数据集 yaml 不存在: {ds_yaml}"

    cmd = [
        str(PY), str(REPO / "train_r2.py"),
        "--data", str(ds_yaml),
        "--weights", str(weights_tab[job["model"]]),
        "--name", name,
        "--seed", str(job["seed"]),
        "--device", "0",
        "--project", "runs/train_r2",
        "--surgery", job.get("surgery", "none"),
        "--channels", str(channels),
        "--patience", str(patience),
    ]

    # 复用前必须两个条件都满足：best.pt 在，且上一次日志末尾有完成标记。
    # 只看 best.pt 会把「训练到一半被杀掉、但 ultralytics 已经存过一轮」的实验当成训完。
    if reuse:
        done = TRAIN_OUTPUT / name / "weights" / "best.pt"
        old_log = TRAIN_PROJECT / f"{name}.log"
        finished = False
        if old_log.is_file():
            with open(old_log, encoding="utf-8", errors="replace") as f:
                finished = "训练完成，结果目录" in f.read()
        if done.is_file() and finished:
            return name, True, done, 0.0, ""

    log_path = TRAIN_PROJECT / f"{name}.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    started = time.time()
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
    elapsed = time.time() - started

    best = TRAIN_OUTPUT / name / "weights" / "best.pt"
    if proc.returncode != 0 or not best.is_file():
        return name, False, None, elapsed, f"退出码 {proc.returncode}，日志 {log_path}"
    return name, True, best, elapsed, ""


def run_eval(job, best):
    """在对应数据集的 test split 上评测一个权重。"""
    name = job["name"]
    ds_root = DS_ROOT / DATASETS[job["dataset"]]
    out_dir = EVAL_ROOT / name
    cmd = [
        str(PY), str(REPO / "test_all.py"),
        "--dataset-root", str(ds_root),
        "--weights", str(best),
        "--output-dir", str(out_dir),
    ]
    log_path = EVAL_ROOT / f"{name}.eval.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.run(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        return name, None, f"评测退出码 {proc.returncode}，日志 {log_path}"

    summary = out_dir / "summary.csv"
    if not summary.is_file():
        return name, None, f"没有 summary.csv: {summary}"
    with open(summary, encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return name, None, "summary.csv 是空的"
    return name, rows[0], ""


def build_probe_jobs():
    """探针阶段：只回答"深度到底有没有用""数据多一点有没有用"，两个都锁死 26 各 3 seed。"""
    jobs = []
    for code in PROBES:
        for seed in (0, 1, 2):
            jobs.append({
                "name": f"{code.lower()}_26_s{seed}",
                "model": "26",
                "seed": seed,
                "dataset": code,
            })
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="base",
                    choices=["base", "dataset", "fusion", "all", "surgery", "probe"])
    ap.add_argument("--jobs", type=int, default=3, help="并行几路")
    ap.add_argument("--reuse", action="store_true",
                    help="已有 best.pt 的实验直接复用，不重训（补跑评测用）")
    ap.add_argument("--force", action="store_true",
                    help="无视单实例锁，强行开跑（平时不要用）")
    args = ap.parse_args()

    # 单实例锁：同一个阶段不许同时开两个进程，否则两个进程写同一批目录、
    # ultralytics 会静默建 xxx-2，最后分不清哪个是这次的产物。
    lock = TRAIN_PROJECT / f".lock_{args.stage}"
    TRAIN_PROJECT.mkdir(parents=True, exist_ok=True)
    if lock.is_file() and not args.force:
        print(f"❌ 阶段 {args.stage} 已有进程在跑（锁文件 {lock}）。")
        print("   确认没有在跑之后删掉锁文件，或者加 --force。")
        return 2
    lock.write_text(str(os.getpid()), encoding="utf-8")

    if args.stage == "surgery":
        jobs = build_surgery_jobs()
    elif args.stage == "probe":
        jobs = build_probe_jobs()
    else:
        jobs = build_jobs(args.stage)
    TRAIN_PROJECT.mkdir(parents=True, exist_ok=True)
    EVAL_ROOT.mkdir(parents=True, exist_ok=True)

    print("=" * 78)
    print(f"第二轮实验    阶段 {args.stage}    共 {len(jobs)} 次训练    并行 {args.jobs} 路")
    print("=" * 78)
    for job in jobs:
        print(f"  {job['name']:<14} {job['model']:>2} 代  seed {job['seed']}  {DATASETS[job['dataset']]}")
    print("=" * 78, flush=True)

    results = []
    started_all = time.time()

    # 训练阶段：跑满 --jobs 路
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = {}
        for job in jobs:
            futures[pool.submit(run_train, job, args.reuse)] = job
        for future in as_completed(futures):
            job = futures[future]
            name, ok, best, elapsed, err = future.result()
            status = "OK" if ok else "失败"
            print(f"[训练] {name:<14} {status}  {elapsed/60:.1f} 分钟  {err}", flush=True)
            results.append({"job": job, "trained": ok, "weights": best, "err": err})

    trained = [r for r in results if r["trained"]]
    print(f"\n训练完成 {len(trained)}/{len(jobs)}，用时 {(time.time()-started_all)/60:.1f} 分钟\n", flush=True)

    # 评测阶段：串行（单卡，并行没意义）
    rows_out = []
    for item in trained:
        job = item["job"]
        name, row, err = run_eval(job, item["weights"])
        if row is None:
            print(f"[评测] {name:<14} 失败  {err}", flush=True)
            rows_out.append({
                "experiment": name, "model": job["model"], "seed": job["seed"],
                "dataset": job["dataset"], "nme": "", "hit": "", "avg_ms": "", "error": err,
            })
            continue
        nme = row.get("nme") or row.get("avg_nme") or ""
        hit = row.get("matched") or row.get("hit") or ""
        ms = row.get("avg_ms") or ""
        print(f"[评测] {name:<14} NME {nme}  命中 {hit}  {ms} ms", flush=True)
        rows_out.append({
            "experiment": name, "model": job["model"], "seed": job["seed"],
            "dataset": job["dataset"], "nme": nme, "hit": hit, "avg_ms": ms, "error": "",
        })

    out_csv = EVAL_ROOT / f"runs_{args.stage}.csv"
    with open(out_csv, "w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "experiment", "model", "seed", "dataset", "nme", "hit", "avg_ms", "error"])
        writer.writeheader()
        writer.writerows(rows_out)

    meta = {
        "stage": args.stage, "jobs": args.jobs,
        "total": len(jobs), "trained": len(trained),
        "elapsed_minutes": round((time.time() - started_all) / 60, 1),
    }
    (EVAL_ROOT / f"runs_{args.stage}.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8", newline="\n")

    print("=" * 78)
    print(f"汇总写到 {out_csv}")
    print(f"总用时 {(time.time()-started_all)/60:.1f} 分钟")
    print("=" * 78)

    # 跑完就解锁，下次才能再跑
    if lock.is_file():
        lock.unlink()


if __name__ == "__main__":
    main()
