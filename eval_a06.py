"""A06 独立测试评测：正常评 best+last；--zero 只评 last 的推理期深度置零。"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import statistics
import sys
from pathlib import Path

import a06_rggate  # noqa: F401  权重反序列化需要
import test_all
from a06_rggate import GROUPS, check_model
from collect_a021 import DATA, REPO, SEEDS
from train_a06 import dataset_hash, md5

ROOT = REPO / "runs" / "a06_rggate"


def folder(group, seed):
    return ROOT / group / f"s{seed}"


def weights(group, seed, kind):
    return folder(group, seed) / "train" / "weights" / f"{kind}.pt"


def read_summary(path):
    with path.open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def verify_trained(group, seed):
    base = folder(group, seed)
    meta = json.loads((base / "input.json").read_text(encoding="utf-8"))
    _, _, part = group.split("_")
    if meta["group"] != group or meta["seed"] != seed:
        raise ValueError(f"训练元数据不符：{base}")
    if meta["dataset_sha256"] != dataset_hash(part):
        raise ValueError(f"训练数据已变化：{base}")
    hashes = json.loads((base / "trained.json").read_text(encoding="utf-8"))
    for kind in ("best", "last"):
        path = weights(group, seed, kind)
        if not path.is_file() or md5(path) != hashes.get(kind):
            raise ValueError(f"权重缺失或指纹不符：{path}")
    return meta


def write_gate_stats(path, records):
    rows = []
    for name, values in sorted(records.items()):
        if not values:
            continue
        rows.append({
            "model": name,
            "n_images": len(values),
            "mean": statistics.mean(values),
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min": min(values),
            "max": max(values),
        })
    if not rows:
        raise RuntimeError("没有采到任何门控 g 值")
    with path.open("x", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def actual_gate(model):
    """取本次推理真正用的 RGGate，而不是 YOLO 原始文件里残留的 last_gate。

    ``YOLO.predict`` 会把模型交给预测器里的 AutoBackend，由其再持有实际
    执行前向的模型副本；原 ``model.model.rg_gate.last_gate`` 只停留在训练
    结束时的旧值。这里优先从 predictor -> AutoBackend -> model 向下取。
    """
    predictor = getattr(model, "predictor", None)
    backend = getattr(predictor, "model", None)
    candidates = [getattr(backend, "model", None), backend, getattr(model, "model", None)]
    for candidate in candidates:
        gate = getattr(candidate, "rg_gate", None)
        if gate is not None:
            return gate
    return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=GROUPS)
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--zero", action="store_true")
    parser.add_argument("--refresh-gate", action="store_true",
                        help="保留旧 summary 与旧 gate_stats.stale.csv，只重算推理期门控统计")
    args = parser.parse_args()
    group, seed = args.group, args.seed
    mode, net, part = group.split("_")
    verify_trained(group, seed)
    root, _, points = DATA[part]
    expected = {"hand": 89, "abd": 20}[part]
    dest = folder(group, seed) / ("zero_eval" if args.zero else "eval")
    if dest.exists() and not args.refresh_gate:
        raise FileExistsError(f"拒绝覆盖评测输出：{dest}")
    if args.refresh_gate and not dest.exists():
        raise FileNotFoundError(f"没有可刷新的评测输出：{dest}")
    work_dest = dest.with_name(dest.name + "_gate_refresh") if args.refresh_gate else dest
    if args.refresh_gate and work_dest.exists():
        raise FileExistsError(f"刷新临时目录已存在：{work_dest}")
    kinds = ("last",) if args.zero else ("best", "last")
    weight_paths = [weights(group, seed, kind) for kind in kinds]
    original_load = test_all.load_model
    original_read = test_all.read_image
    original_run = test_all.ev.run_pose_model
    gate_records = {}

    def load_external(path):
        model, _, head = original_load(path)
        check_model(model.model, group)
        model._a06_name = Path(path).stem
        return model, 4, head

    def run_with_gate(model, image, conf, imgsz):
        result = original_run(model, image, conf, imgsz)
        gate = actual_gate(model)
        name = getattr(model, "_a06_name", None)
        if gate is not None and gate.last_gate is not None and name is not None:
            gate_records.setdefault(name, []).append(float(gate.last_gate.mean().item()))
        return result

    def read_zero(path, channels):
        image = original_read(path, channels)
        if channels == 4:
            image = image.copy()
            image[:, :, 3] = 0
        return image

    old_argv = sys.argv
    try:
        if args.zero:
            test_all.read_image = read_zero
        test_all.load_model = load_external
        test_all.ev.run_pose_model = run_with_gate
        sys.argv = [
            "test_all.py", "--split", "test", "--dataset-root", str(root),
            "--kpt", str(points), "--conf", "0.05", "--match-iou", "0.50",
            "--imgsz", "640", "--weights", *map(str, weight_paths),
            "--output-dir", str(work_dest),
        ]
        print("A06 评测命令", " ".join(sys.argv), flush=True)
        test_all.main()
    finally:
        test_all.load_model = original_load
        test_all.read_image = original_read
        test_all.ev.run_pose_model = original_run
        sys.argv = old_argv

    summary_path = work_dest / "summary.csv"
    config_path = work_dest / "run_config.json"
    if not summary_path.is_file() or not config_path.is_file():
        raise RuntimeError(f"评测未产生产物：{work_dest}")
    rows = read_summary(summary_path)
    if [r["model"] for r in rows] != list(kinds):
        raise ValueError(f"评测模型清单不符：{work_dest} {[r['model'] for r in rows]}")
    for row in rows:
        if int(row["total"]) != expected or int(row["matched"]) != expected:
            raise ValueError(f"未满命中或帧数不符：{work_dest} {row}")
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    if cfg.get("split") != "test" or int(cfg.get("total_images", -1)) != expected:
        raise ValueError(f"评测口径不符：{config_path} {cfg}")
    for kind in kinds:
        if len(gate_records.get(kind, [])) != expected:
            raise ValueError(
                f"门控采样数不符：{work_dest} {kind} {len(gate_records.get(kind, []))} != {expected}"
            )
    if args.refresh_gate:
        old_rows = read_summary(dest / "summary.csv")
        # 计时列每次推理都不同，刷新门控只核对与结果相关的稳定字段。
        stable_rows = [{k: v for k, v in row.items() if k != "avg_ms"} for row in rows]
        stable_old_rows = [
            {k: v for k, v in row.items() if k != "avg_ms"} for row in old_rows
        ]
        if stable_rows != stable_old_rows:
            raise ValueError(f"刷新后的成绩与旧 summary 不同，拒绝替换门控：{dest}")
    write_gate_stats(work_dest / "gate_stats.csv", gate_records)
    if args.refresh_gate:
        old_stats = dest / "gate_stats.csv"
        stale_stats = dest / "gate_stats.stale.csv"
        if stale_stats.exists():
            raise FileExistsError(f"旧门控备份已存在：{stale_stats}")
        old_stats.replace(stale_stats)
        (work_dest / "gate_stats.csv").replace(old_stats)
        shutil.rmtree(work_dest)
    print("A06 评测通过", group, seed, "zero" if args.zero else "normal", flush=True)


if __name__ == "__main__":
    main()
