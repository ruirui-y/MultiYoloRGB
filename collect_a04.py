"""A04 逐组前台执行。plan 与 summary 均不启动训练，评测只允许 val。"""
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
from a04_fusion import GROUPS, MODES, SOURCES, check_model
from train_a04 import ROOT, REPO, SEEDS, KINDS, DATA, metadata, dataset_hash, check_admission, md5


def event(group, seed, action, **details):
    row = dict(at=datetime.now().astimezone().isoformat(), group=group, seed=seed, action=action, **details)
    with (ROOT / group / 'progress.jsonl').open('a', encoding='utf-8') as stream:
        print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    print(row, flush=True)


def launch(group, seed, stage):
    log = ROOT / group / f's{seed}.{stage}.log'
    args = ['train_a04.py'] if stage == 'train' else ['collect_a04.py', '_val']
    cmd = [sys.executable, '-u', *args, group, str(seed)]
    line = subprocess.list2cmdline(cmd)
    start = monotonic()
    with log.open('x', encoding='utf-8') as stream:
        event(group, seed, stage + '_start', cmd=line, log=str(log))
        print(line, file=stream, flush=True)
        subprocess.run(cmd, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, check=True,
                       env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})
    event(group, seed, stage + '_exit0', seconds=round(monotonic() - start, 2))


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def weights(group, seed, digest):
    folder = ROOT / group / f's{seed}'
    meta = load(folder / 'input.json')
    expected = metadata(group, seed, digest)
    if any(meta[key] != value for key, value in expected.items()):
        raise ValueError(f'配置或指纹改变 {folder}')
    paths = [folder / 'train/weights' / f'{k}.pt' for k in KINDS]
    hashes = load(folder / 'trained.json')
    if any(md5(p) != hashes[p.stem] for p in paths):
        raise ValueError(f'权重改变 {folder}')
    return paths


def evaluate(group, seed):
    # 单独进程内替换加载入口。保留 A02.1 的逐图读取、预测、匹配和口径。
    import test_all
    part = group.split('_')[2]
    root, _, points = DATA[part]
    digest = dataset_hash(part)
    check_admission(part, digest)
    paths = weights(group, seed, digest)
    dest = ROOT / group / f's{seed}' / 'val'
    if dest.exists():
        raise FileExistsError(dest)
    original = test_all.load_model
    argv = sys.argv

    def load_external(path):
        model, _, head = original(path)
        check_model(model.model, group)
        print('A04 输入', path, 'BGRD', model.model.external_channels, flush=True)
        return model, model.model.external_channels, head

    try:
        test_all.load_model = load_external
        sys.argv = ['test_all.py', '--split', 'val', '--dataset-root', str(root), '--kpt', str(points),
                    '--conf', '0.05', '--match-iou', '0.50', '--imgsz', '640',
                    '--weights', *map(str, paths), '--output-dir', str(dest)]
        print(subprocess.list2cmdline(sys.argv), flush=True)
        test_all.main()
    finally:
        test_all.load_model = original
        sys.argv = argv


def raw_rows(group, seed, digest):
    mode, net, part = group.split('_')
    folder = ROOT / group / f's{seed}'
    paths = weights(group, seed, digest)
    visible = base.manifest(part)
    cfg = load(folder / 'val/run_config.json')
    expected = 'Pose' if mode in ('rgb', 'early') else 'FusionPose'
    if cfg['ultralytics'] != '8.4.175' or any(w['head'] != expected for w in cfg['weights']):
        raise ValueError(f'推理头或版本不符 {folder}')
    for image in base.read_csv(folder / 'val/per_image.csv'):
        for kind in KINDS:
            hit = image[f'{kind}_matched']
            if hit not in ('True', 'False'):
                raise ValueError(f'命中标记异常 {folder}')
            if hit == 'True':
                fields = [f'{kind}_nme'] + [f'{kind}_k{i}_px' for i in range(DATA[part][2])]
                if any(not math.isfinite(float(image[f])) or float(image[f]) < 0 for f in fields if image[f]):
                    raise ValueError(f'逐图指标异常 {folder}')
    for r in base.collect(f'{part}_{net}_rgbd', seed, visible, folder=folder / 'val', weights_dir=paths[0].parent):
        r['mode'] = mode
        yield dict(group=group, **r)


def verify_saved(path, rows):
    actual = base.read_csv(path)
    if actual != [{k: '' if v is None else str(v) for k, v in r.items()} for r in rows]:
        raise ValueError(f'与原始证据不一致 {path}')


def group_rows(rows):
    table = []
    for kind in KINDS:
        runs = [r for r in rows if r['kind'] == kind]
        if [r['seed'] for r in runs] != list(SEEDS) or len({r['group'] for r in runs}) != 1:
            raise ValueError('种子不完整或混组')
        full = all(r['matched'] == r['total'] and r['valid_points'] == r['gt_points'] for r in runs)
        values = [r['nme'] for r in runs]
        entry = dict(group=runs[0]['group'], kind=kind, full=full,
                     mean=stats.mean(values) if full else None, std=stats.stdev(values) if full else None)
        for key in ('matched', 'total', 'valid_points', 'gt_points'):
            entry[key] = sum(r[key] for r in runs)
        table.append(entry)
    return table


def compare(rows, refs):
    table = []
    for r, ref in zip(group_rows(rows), group_rows(refs), strict=True):
        if r['group'].split('_')[1:] != ref['group'].split('_')[1:]:
            raise ValueError('部位或骨干不一致')
        kind = r['kind']
        a = [x['nme'] for x in rows if x['kind'] == kind]
        b = [x['nme'] for x in refs if x['kind'] == kind]
        ok = r['full'] and ref['full'] and min(b) > 0
        r.update(reference=ref['group'], base_mean=ref['mean'], base_std=ref['std'],
                 delta_pct=None, wins=None, passed=False, status='不可排名')
        for seed in SEEDS:
            r[f's{seed}_delta_pct'] = 100 * (a[seed] / b[seed] - 1) if ok else None
        if ok:
            delta = 100 * (r['mean'] / ref['mean'] - 1)
            wins = sum(x < y for x, y in zip(a, b))
            passed = delta <= -10 and wins == 3 and r['std'] <= ref['std']
            r.update(delta_pct=delta, wins=wins, passed=passed, status='单项达标' if passed else '未达标')
        table.append(r)
    return table


def references(group):
    mode, net, part = group.split('_')
    if mode == 'rgb':
        return []
    refs = ['rgb'] if mode == 'early' else ['early', 'rgb']
    if mode == 'gray4':
        refs.append('p4')
    if mode == 'gate':
        refs.append('all')
    return [f'{m}_{net}_{part}' for m in refs]


def accepted(group, digest):
    rows = []
    for seed in SEEDS:
        batch = list(raw_rows(group, seed, digest))
        verify_saved(ROOT / group / f's{seed}/accepted.csv', batch)
        rows.extend(batch)
    verify_saved(ROOT / group / 'group.csv', group_rows(rows))
    return rows


def comparisons(rows, refs):
    pairs = []
    for other in refs:
        # gray4 后于 p4 完成，报告方向始终是深度相对亮度。
        if rows[0]['mode'] == 'gray4' and other[0]['mode'] == 'p4':
            pairs.extend(compare(other, rows))
        else:
            pairs.extend(compare(rows, other))
    return pairs


def run(group, action):
    part = group.split('_')[2]
    dest = ROOT / group
    digest = dataset_hash(part)
    check_admission(part, digest)
    refs = [accepted(name, digest) for name in references(group)]
    if action == 'run':
        dest.mkdir(parents=True, exist_ok=False)
    elif not dest.is_dir() or (dest / 'group.csv').exists() or (dest / 'pairs.csv').exists():
        raise RuntimeError('检查中断目录，禁止覆盖组表或重复运行')
    rows = []
    for seed in SEEDS:
        folder = dest / f's{seed}'
        record = folder / 'accepted.csv'
        try:
            if not record.exists():
                if not (folder / 'trained.json').exists():
                    if folder.exists() or (dest / f's{seed}.train.log').exists():
                        raise RuntimeError('已有不完整训练，保留现场')
                    launch(group, seed, 'train')
                if (folder / 'val').exists() or (dest / f's{seed}.val.log').exists():
                    raise RuntimeError('已有未验收评测，保留现场')
                launch(group, seed, 'val')
            batch = list(raw_rows(group, seed, digest))
            if record.exists():
                verify_saved(record, batch)
            else:
                base.save(record, batch)
                event(group, seed, 'accepted', rows=batch)
            rows.extend(batch)
        except Exception as exc:
            event(group, seed, 'stop', error=repr(exc))
            raise
    pairs = comparisons(rows, refs)
    if pairs:
        base.save(dest / 'pairs.csv', pairs)
    table = group_rows(rows)
    base.save(dest / 'group.csv', table)
    event(group, None, 'group_complete', results=table, comparisons=pairs)


def report_lines(table, pairs):
    """输出可直接粘贴的两行 Markdown，不自动改共享文档。"""
    for row in table:
        group, kind = row['group'], row['kind']
        score = f"{row['mean']:.6f}±{row['std']:.6f}" if row['full'] else '不可排名'
        values = ['A04结果', group, kind, score, f"{row['matched']}/{row['total']}",
                  f"{row['valid_points']}/{row['gt_points']}"]
        for ref in ('early', 'rgb'):
            match = next((p for p in pairs if p['group'] == group and p['kind'] == kind
                          and p['reference'].startswith(ref + '_')), None)
            if match is None:
                values.append('—')
            else:
                values.append('不可排名' if match['delta_pct'] is None else f"{match['delta_pct']:+.2f}%")
        print('| ' + ' | '.join(values) + ' |')


def summarize():
    dest = ROOT / 'summary'
    if dest.exists():
        raise FileExistsError(dest)
    data = {part: dataset_hash(part) for part in DATA}
    for part, digest in data.items():
        check_admission(part, digest)
    batches, table, pairs = {}, [], []
    for group in GROUPS:
        rows = accepted(group, data[group.split('_')[2]])
        batches[group] = rows
        table.extend(group_rows(rows))
        extra = comparisons(rows, [batches[k] for k in references(group)])
        if extra:
            verify_saved(ROOT / group / 'pairs.csv', extra)
            pairs.extend(extra)
    scores = []
    for mode in MODES:
        if mode in ('rgb', 'early', 'gray4'):
            continue
        for net in SOURCES:
            entry = dict(mode=mode, backbone=net)
            for ref in ('early', 'rgb'):
                cells = [r for r in pairs if r['group'].startswith(f'{mode}_{net}_')
                         and r['reference'].startswith(ref + '_')]
                if len(cells) != 4:
                    raise RuntimeError('缺少双部位双检查点配对')
                entry[ref + '_passed'] = sum(r['passed'] for r in cells)
                entry[ref + '_unranked'] = sum(r['status'] == '不可排名' for r in cells)
            scores.append(entry)
    dest.mkdir(exist_ok=False)
    for name, rows in [('runs', [r for batch in batches.values() for r in batch]), ('groups', table),
                       ('pairs', pairs), ('screen', scores)]:
        base.save(dest / f'{name}.csv', rows)
        print(name, len(rows), dest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('plan', 'run', 'continue', 'summary', 'report', '_val'))
    parser.add_argument('group', nargs='?', choices=GROUPS)
    parser.add_argument('seed', nargs='?', type=int, choices=SEEDS)
    args = parser.parse_args()
    if (args.action in ('run', 'continue', 'report', '_val')) != bool(args.group) or (args.action == '_val') != (args.seed is not None):
        parser.error('run/continue/report 指定单组，plan/summary 无参数，_val 仅内部使用')
    if args.action == 'plan':
        for i, name in enumerate(GROUPS, 1):
            print(i, name)
    elif args.action == 'summary':
        summarize()
    elif args.action == 'report':
        folder = ROOT / args.group
        table = base.read_csv(folder / 'group.csv')
        pairs = base.read_csv(folder / 'pairs.csv') if references(args.group) else []
        for row in table:
            row['full'] = row['full'] == 'True'
            if row['full']:
                row['mean'], row['std'] = float(row['mean']), float(row['std'])
        for pair in pairs:
            pair['delta_pct'] = float(pair['delta_pct']) if pair['delta_pct'] else None
        report_lines(table, pairs)
    elif args.action == '_val':
        evaluate(args.group, args.seed)
    else:
        run(args.group, args.action)
