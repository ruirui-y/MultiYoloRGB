"""单组串行训练和验证，或只读已有结果做汇总。没有 test 和全自动跨组入口。"""
import argparse
import json
import math
import os
import statistics as stats
import subprocess
import sys
from datetime import datetime
from time import monotonic

import collect_a021 as base
from train_a03 import DATA, GROUPS, KINDS, OPTIONS, REPO, ROOT, SEEDS, inputs, md5


def log_event(group, seed, event, **extra):
    entry = dict(time=datetime.now().astimezone().isoformat(), group=group, seed=seed, event=event, **extra)
    with (ROOT / group / 'progress.jsonl').open('a', encoding='utf-8') as stream:
        print(json.dumps(entry, ensure_ascii=False), file=stream)
    print(entry, flush=True)


def launch(group, seed, stage, args):
    log = ROOT / group / f's{seed}.{stage}.log'
    cmd = [sys.executable, '-u', *map(str, args)]
    line = subprocess.list2cmdline(cmd)
    start = monotonic()
    with log.open('x', encoding='utf-8') as stream:
        print(line, file=stream, flush=True)
        log_event(group, seed, stage + '_start', cmd=line, log=str(log))
        subprocess.run(cmd, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    log_event(group, seed, stage + '_exit0', seconds=round(monotonic() - start, 2))


def baseline(group):
    _, net, part = group.split('_')
    visible = base.manifest(part)
    source = f'{part}_{net}_rgbd'
    stored = base.read_csv(base.OUT / 'summary/runs.csv')
    index = {}
    for seed in SEEDS:
        for r in base.collect(source, seed, visible):
            matches = [s for s in stored if all(str(r[k]) == s[k] for k in ('part', 'backbone', 'mode', 'seed', 'kind'))]
            if (len(matches) != 1 or matches[0]['md5'] != r['md5'] or r['matched'] != r['total']
                    or not r['nme'] > 0 or not math.isclose(float(matches[0]['nme']), r['nme'])):
                raise ValueError(f'A02.1 基准不一致：{source} s{seed} {r["kind"]}')
            index[seed, r['kind']] = r
    return index


def weights(group, seed):
    folder = ROOT / group / f's{seed}'
    meta = json.loads((folder / 'input.json').read_text(encoding='utf-8'))
    data, start = inputs(group)
    if (meta['group'] != group or meta['seed'] != seed or meta['options'] != OPTIONS
            or meta['yaml_md5'] != md5(data) or meta['start_md5'] != md5(start)
            or any(md5(REPO / name) != value for name, value in meta['code'].items())):
        raise ValueError(f'训练配置或源码发生变化：{folder}')
    hashes = json.loads((folder / 'trained.json').read_text(encoding='utf-8'))
    paths = [folder / 'train/weights' / f'{k}.pt' for k in KINDS]
    if any(md5(p) != hashes[p.stem] for p in paths):
        raise ValueError(f'检查点指纹改变：{folder}')
    return paths


def rows_for(group, seed, ref):
    variant, net, part = group.split('_')
    folder = ROOT / group / f's{seed}'
    paths = weights(group, seed)
    rows = base.collect(f'{part}_{net}_rgbd', seed, base.manifest(part), folder=folder / 'val',
                        weights_dir=paths[0].parent)
    for row in rows:
        old = ref[seed, row['kind']]
        ok = row['matched'] == row['total'] and row['valid_points'] == old['valid_points']
        delta = 100 * (row['nme'] / old['nme'] - 1) if ok else None
        yield dict(group=group, variant=variant, **row, base_nme=old['nme'], base_md5=old['md5'],
                   base_source=old['source'], delta_pct=delta)


def compare(rows, kind):
    runs = [r for r in rows if r['kind'] == kind]
    if [r['seed'] for r in runs] != list(SEEDS):
        raise ValueError('必须按 0/1/2 配齐种子')
    complete = all(r['delta_pct'] is not None for r in runs)
    group = runs[0]['group']
    old = [r['base_nme'] for r in runs]
    current = [r['nme'] for r in runs]
    result = dict(group=group, kind=kind, matched=sum(r['matched'] for r in runs),
                  total=sum(r['total'] for r in runs), valid_points=sum(r['valid_points'] for r in runs),
                  gt_points=sum(r['gt_points'] for r in runs), base_mean=stats.mean(old), base_std=stats.stdev(old),
                  mean=None, std=None, delta_pct=None, wins=None, status='命中或有效点不齐，不排名')
    for r in runs:
        result[f's{r["seed"]}_delta_pct'] = r['delta_pct']
    if complete:
        mean, std = stats.mean(current), stats.stdev(current)
        delta = 100 * (mean / result['base_mean'] - 1)
        wins = sum(r['delta_pct'] < 0 for r in runs)
        status = '有迹象，未达标' if delta < 0 else '本轮未改善'
        if delta <= -10 and wins == 3 and std <= result['base_std']:
            status = '单项达标，待交叉确认'
        result.update(mean=mean, std=std, delta_pct=delta, wins=wins, status=status)
    return result


def run_group(group, action):
    _, net, part = group.split('_')
    root, _, points = DATA[part]
    dest = ROOT / group
    inputs(group)
    ref = baseline(group)
    if action == 'run':
        dest.mkdir(parents=True, exist_ok=False)
    elif not dest.is_dir():
        raise FileNotFoundError(dest)
    if (dest / 'group.csv').exists():
        raise FileExistsError(f'{group} 已汇总，不重复运行')
    rows = []
    for seed in SEEDS:
        folder = dest / f's{seed}'
        record = folder / 'accepted.csv'
        try:
            if not record.exists():
                if not (folder / 'trained.json').exists():
                    if folder.exists() or (dest / f's{seed}.train.log').exists():
                        raise RuntimeError(f'训练未完整结束，保留现场：{folder}')
                    launch(group, seed, 'train', ['train_a03.py', group, seed])
                paths = weights(group, seed)
                if (folder / 'val').exists() or (dest / f's{seed}.val.log').exists():
                    raise RuntimeError(f'已有未验收评测，保留现场：{folder}')
                launch(group, seed, 'val', ['test_all.py', '--split', 'val', '--dataset-root', root,
                       '--kpt', points, '--weights', *paths, '--output-dir', folder / 'val'])
            current = list(rows_for(group, seed, ref))
            if record.exists():
                if base.read_csv(record) != serialized(current):
                    raise ValueError(f'记录与原始数据不一致：{record}')
            else:
                base.save(record, current)
                log_event(group, seed, 'accepted', rows=current)
            rows.extend(current)
        except Exception as exc:
            log_event(group, seed, 'stop', error=repr(exc))
            raise
    table = [compare(rows, kind) for kind in KINDS]
    base.save(dest / 'group.csv', table)
    log_event(group, None, 'group_complete', results=table)


def serialized(rows):
    return [{k: '' if v is None else str(v) for k, v in r.items()} for r in rows]


def summarize():
    rows, table = [], []
    for group in GROUPS:
        ref = baseline(group)
        current = []
        for seed in SEEDS:
            batch = list(rows_for(group, seed, ref))
            if base.read_csv(ROOT / group / f's{seed}/accepted.csv') != serialized(batch):
                raise ValueError(f'{group} s{seed} 与验收记录不一致')
            current.extend(batch)
        pairs = [compare(current, kind) for kind in KINDS]
        if base.read_csv(ROOT / group / 'group.csv') != serialized(pairs):
            raise ValueError(f'{group} 与组表不一致')
        table.extend(pairs)
        rows.extend(current)
    dest = ROOT / 'summary'
    dest.mkdir(exist_ok=False)
    base.save(dest / 'runs.csv', rows)
    base.save(dest / 'pairs.csv', table)
    print(dest, '逐权重', len(rows), '配对', len(table))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'run', 'continue', 'summary'])
    parser.add_argument('group', nargs='?', choices=GROUPS)
    args = parser.parse_args()
    if (args.action in ('run', 'continue')) != bool(args.group):
        parser.error('仅 run / continue 必须指定一个组名')
    if args.action == 'plan':
        for i, group in enumerate(GROUPS, 1):
            print(i, group)
    elif args.action == 'summary':
        summarize()
    else:
        run_group(args.group, args.action)
