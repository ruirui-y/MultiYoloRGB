"""A02.1：每次前台评一组，最后按同部位、骨干、种子和检查点配对。只读 val。"""

import argparse
import csv
import hashlib
import json
import math
import os
import statistics as stats
import subprocess
import sys
from itertools import product
from pathlib import Path

import paths

REPO = Path(__file__).resolve().parent
OUT = REPO / 'runs' / 'a021_val'
R10 = REPO.parent / 'yolov8_rgbd_detection' / 'runs' / 'pose' / 'runs' / 'train_r2'
DATA = {
    'hand': (paths.HAND_BACK_ROOT / 'datasets' / 'hand_r2', 30, 7),
    'abd': (paths.ABDOMEN_ROOT / 'datasets' / 'abdomen_dataset', 20, 3),
}
GROUPS = ['_'.join(parts) for parts in product(DATA, ('v8', 'v11'), ('rgb', 'rgbd'))]
KINDS = ('best', 'last')
SEEDS = (0, 1, 2)


def checkpoint(group, seed, kind):
    part, net, mode = group.split('_')
    if part == 'hand' and mode == 'rgbd':
        run = R10 / f'r10_{net}_e120_s{seed}'
    else:
        run = REPO / 'runs' / 'a02_train' / f'a02_{group}_s{seed}'
    return run / 'weights' / f'{kind}.pt'


def manifest(part):
    """不取交集凑数：两种输入的帧名、标签数值和关键点数必须一致。"""
    root, count, points = DATA[part]
    labels = {}
    for mode in ('rgb', 'rgbd'):
        images = [p.stem for p in (root / mode / 'images/val').iterdir()
                  if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}]
        current = {p.stem: tuple(map(float, p.read_text(encoding='utf-8-sig').split()))
                   for p in (root / mode / 'labels/val').glob('*.txt')}
        if len(images) != count or len(current) != count or set(images) != current.keys():
            raise ValueError(f'{root}/{mode} 验证图与标签必须一一对应，共 {count} 帧')
        if labels and labels != current:
            raise ValueError(f'{part} 两种输入的验证标签不一致')
        labels = current
    for stem, values in labels.items():
        if len(values) != 5 + 3 * points or not all(map(math.isfinite, values)):
            raise ValueError(f'{stem} 标注格式不符')
    return {stem: sum(v > 0 for v in values[7::3]) for stem, values in labels.items()}


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def save(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def collect(group, seed, visible, *, folder=None, weights_dir=None):
    # A03 显式传自己的结果和权重目录，共用逐图验收，不改 A02.1 默认路径。
    part, net, mode = group.split('_')
    root, count, points = DATA[part]
    if folder is None:
        folder = OUT / group / f's{seed}'
    config = json.loads((folder / 'run_config.json').read_text(encoding='utf-8'))
    expected = dict(split='val', total_images=count, imgsz=640, conf=0.05, match_iou=0.50)
    if Path(config['dataset_root']).resolve() != root.resolve() or any(config[k] != v for k, v in expected.items()):
        raise ValueError(f'{folder} 数据或评测口径不符')
    images = read_csv(folder / 'per_image.csv')
    summary = read_csv(folder / 'summary.csv')
    if len(images) != count or {r['image'] for r in images} != visible.keys():
        raise ValueError(f'{folder} 逐图清单不完整')
    if [r['model'] for r in summary] != list(KINDS) or len(config['weights']) != 2:
        raise ValueError(f'{folder} 必须同时有 best 和 last')
    for kind, item, weight in zip(KINDS, summary, config['weights']):
        path = checkpoint(group, seed, kind) if weights_dir is None else weights_dir / f'{kind}.pt'
        if Path(weight['path']) != path or weight['name'] != kind or weight['channels'] != len(mode):
            raise ValueError(f'{folder} 权重来源或通道不符：{weight}')
        hits = [r for r in images if r[f'{kind}_matched'] == 'True']
        errors = [float(r[f'{kind}_nme']) for r in hits]
        nme = stats.mean(errors) if hits else None
        if len(hits) != int(item['matched']) or int(item['total']) != count or (
                hits and (not math.isfinite(nme) or not math.isclose(nme, float(item['nme'])))):
            raise ValueError(f'{folder}/{kind} 逐图结果与汇总不符')
        for r in hits:
            if sum(bool(r[f'{kind}_k{k}_px']) for k in range(points)) != visible[r['image']]:
                raise ValueError(f"{folder}/{kind} 有效点数不符：{r['image']}")
        row = dict(part=part, backbone=net, mode=mode, seed=seed, kind=kind, nme=nme,
                   matched=len(hits), total=count, valid_points=sum(visible[r['image']] for r in hits),
                   gt_points=sum(visible.values()), source=str(folder), weights=str(path),
                   md5=hashlib.md5(path.read_bytes()).hexdigest())
        row.update({f'k{k}_px': item.get(f'k{k}_px', '') for k in range(7)})
        yield row


def evaluate(group):
    part = group.split('_')[0]
    root, _, points = DATA[part]
    visible = manifest(part)
    for seed in SEEDS:
        folder = OUT / group / f's{seed}'
        weights = [checkpoint(group, seed, kind) for kind in KINDS]
        for path in weights:
            if not path.is_file():
                raise FileNotFoundError(path)
        log = folder.with_suffix('.log')
        folder.parent.mkdir(parents=True, exist_ok=True)
        if folder.exists() or log.exists():
            raise FileExistsError(f'{folder} 或日志已有记录，禁止覆盖')
        cmd = [sys.executable, '-u', str(REPO / 'test_all.py'), '--split', 'val', '--dataset-root', str(root),
               '--kpt', str(points), '--weights', *map(str, weights), '--output-dir', str(folder)]
        print(subprocess.list2cmdline(cmd), flush=True)
        with log.open('x', encoding='utf-8') as stream:
            print(subprocess.list2cmdline(cmd), file=stream, flush=True)
            subprocess.run(cmd, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True,
                           env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
        for row in collect(group, seed, visible):
            print(row, flush=True)


def summarize():
    rows, groups, pairs = [], [], []
    for group in GROUPS:
        part, net, mode = group.split('_')
        visible = manifest(part)
        batch = [r for seed in SEEDS for r in collect(group, seed, visible)]
        rows.extend(batch)
        for kind in KINDS:
            runs = [r for r in batch if r['kind'] == kind]
            full = all(r['matched'] == r['total'] for r in runs)
            entry = dict(part=part, backbone=net, mode=mode, kind=kind, full_hits=full,
                         matched=sum(r['matched'] for r in runs), total=sum(r['total'] for r in runs),
                         valid_points=sum(r['valid_points'] for r in runs))
            for field in ['nme'] + [f'k{k}_px' for k in range(7)]:
                values = [float(r[field]) for r in runs if r[field] not in ('', None)]
                ok = full and len(values) == len(SEEDS)
                entry[field + '_mean'] = stats.mean(values) if ok else None
                entry[field + '_std'] = stats.stdev(values) if ok else None
            groups.append(entry)

    index = {(r['part'], r['backbone'], r['kind'], r['seed'], r['mode']): r for r in rows}
    for part, net, kind in product(DATA, ('v8', 'v11'), KINDS):
        pair = dict(part=part, backbone=net, kind=kind)
        rgb, rgbd = [], []
        for seed in SEEDS:
            a, b = [index[part, net, kind, seed, mode] for mode in ('rgb', 'rgbd')]
            ok = a['matched'] == b['matched'] == a['total'] and a['nme'] > 0
            pair[f's{seed}_delta_pct'] = 100 * (b['nme'] / a['nme'] - 1) if ok else None
            if ok:
                rgb.append(a['nme'])
                rgbd.append(b['nme'])
        complete = len(rgb) == len(SEEDS)
        pair['paired_seeds'] = len(rgb)
        pair['delta_pct_mean'] = 100 * (stats.mean(rgbd) / stats.mean(rgb) - 1) if complete else None
        pair['rgbd_wins'] = sum(b < a for a, b in zip(rgb, rgbd)) if complete else None
        pairs.append(pair)
    dest = OUT / 'summary'
    dest.mkdir(exist_ok=False)
    for name, data in [('runs', rows), ('groups', groups), ('pairs', pairs)]:
        save(dest / f'{name}.csv', data)
        print(name, len(data), dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=[*GROUPS, 'summary'])
    action = parser.parse_args().action
    if action == 'summary':
        summarize()
    else:
        evaluate(action)
