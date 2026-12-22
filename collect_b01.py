"""手背 S8 第五路对照。plan 只列计划，audit 只核材料，run 单组，summary 只读分数并写汇总。"""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import yaml

REPO = Path(__file__).resolve().parent
ROOT = REPO / 'runs/b01'
OLD = REPO.parent / 'yolov8_rgbd_detection/runs/pose/runs/train_r2'
DATA = REPO.parent / 'Resource/hand_back/datasets'
REAL = DATA / 'hand_r2/rgbd'
FUSED = DATA / 'hand_r2_fuse/rgbd'
GEN = DATA / 'hand_r2_gen/rgbd'
START = REPO / 'yolo26_4ch/yolo26n-pose_4ch.pt'
CONFIG = REAL / 'data_rgbd.yaml'
LABELS = REAL / 'labels'
SEEDS = (0, 1, 2)
KINDS = ('best', 'last')
# A 沿用旧训练读图方式。第五路清零发生在模型里，保留第四路和洞掩码。
GROUPS = {'A': ('nogen', FUSED), 'B': ('full', REAL), 'C': ('full', GEN), 'D': ('full', FUSED)}
HISTORY = {'A': 's8_nogen_26', 'D': 's8_dhca_26'}
FIXED = dict(epochs=120, patience=120, batch=4, imgsz=640, amp=False, workers=0, deterministic=True,
             fliplr=0, flipud=0, mosaic=0, mixup=0, hsv_h=0, hsv_s=0, hsv_v=0, degrees=10, translate=.1,
             scale=.2, lr0=.0005, lrf=.01, warmup_epochs=10, optimizer='auto')


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save(path, obj):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)


def load(path):
    return json.loads(path.read_text(encoding='utf-8'))


def check_images(real, gen, fused, stem):
    import numpy as np
    for im in (real, gen, fused):
        if im is None or im.ndim != 3 or im.shape[2] != 4 or im.dtype != np.uint8:
            raise ValueError(f'{stem} 需要 8 位四通道 PNG')
        if not np.array_equal(real[:, :, :3], im[:, :, :3]):
            raise ValueError(f'{stem} 彩色像素不一致')
    valid = real[:, :, 3] != 0
    if not np.array_equal(real[:, :, 3][valid], fused[:, :, 3][valid]):
        raise ValueError(f'{stem} 融合图改动了洞外像素')
    if not gen[:, :, 3].all() or not fused[:, :, 3].all():
        raise ValueError(f'{stem} 生成或融合图仍有空洞')


def admission():
    import cv2
    from eval_s8 import paired_stems, _EVAL_SCRIPT, _LOCKED_VERSION
    cfg = yaml.safe_load(CONFIG.read_text(encoding='utf-8-sig'))
    if (Path(cfg['path']).resolve() != REAL or cfg['channels'] != 4 or cfg['kpt_shape'] != [7, 3]
            or cfg['train'] != 'images/train' or cfg['val'] != 'images/val'):
        raise ValueError(CONFIG)
    hashes = {}
    for split, count in [('train', 146), ('val', 30)]:
        for source in (REAL, GEN, FUSED):
            stems = paired_stems(REAL / 'images', source / 'images', source / 'labels', split, count)
        h = hashlib.sha256()
        for stem in stems:
            paths = [r / 'images' / split / f'{stem}.png' for r in (REAL, GEN, FUSED)]
            check_images(*(cv2.imread(str(p), cv2.IMREAD_UNCHANGED) for p in paths), stem)
            labels = [r / 'labels' / split / f'{stem}.txt' for r in (REAL, GEN, FUSED)]
            texts = [p.read_text(encoding='utf-8-sig').split() for p in labels]
            if (any(t != texts[0] for t in texts) or len(texts[0]) != 26
                    or any(float(v) <= 0 for v in texts[0][7::3])):
                raise ValueError(f'{split}/{stem} 标签不一致或关键点数量异常')
            for path in paths + labels:
                h.update(f'{path.relative_to(DATA).as_posix()} {digest(path)}\n'.encode())
        hashes[split] = h.hexdigest()
    files = [START, CONFIG, _EVAL_SCRIPT, *(REPO / f'{s}.py' for s in ('collect_b01', 'eval_s8', 's8_dh_ca', 'train_s8'))]
    return dict(data=hashes, ultralytics=_LOCKED_VERSION, files={str(p): digest(p) for p in files})


def training_record(folder, seed, *, project='runs/train_r2'):
    args = yaml.safe_load((folder / 'args.yaml').read_text(encoding='utf-8-sig'))
    fixed = dict(FIXED, seed=seed, project=project, close_mosaic=10)
    for key, value in fixed.items():
        if args.get(key) != value:
            raise ValueError(f'{folder} {key}={args.get(key)}，预期 {value}')
    # project 记录启动参数，save_dir 还要指向正在读取的这次训练，防止串组或串 seed。
    save_dir = args.get('save_dir')
    if not isinstance(save_dir, str) or not save_dir.strip() or Path(save_dir).resolve() != folder.resolve():
        raise ValueError(f'{folder} save_dir={save_dir!r} 与目标目录不符')
    if Path(args['model']).resolve() != START.resolve() or Path(args['data']).resolve() != CONFIG.resolve():
        raise ValueError(f'{folder} 起点或数据路径不一致')
    epochs = [int(row['epoch']) for row in read_csv(folder / 'results.csv')]
    if epochs != list(range(1, 121)):
        raise ValueError(f'{folder} 训练轮次不完整')
    files = ['args.yaml', 'results.csv', 'weights/best.pt', 'weights/last.pt']
    return {name: digest(folder / name) for name in files}


def launch(log, args):
    cmd = [sys.executable, '-u', *map(str, args)]
    print(subprocess.list2cmdline(cmd), flush=True)
    with log.open('x', encoding='utf-8') as stream:
        print(subprocess.list2cmdline(cmd), file=stream, flush=True)
        subprocess.run(cmd, cwd=REPO, check=True, stdout=stream, stderr=subprocess.STDOUT,
                       env={**os.environ, 'PYTHONIOENCODING': 'utf-8'})


def evaluation(group, weight, dest):
    mode, source = GROUPS[group]
    return ['eval_s8.py', '--split', 'val', '--expected-count', 30, '--expect-mode', mode,
            '--real-images', REAL / 'images', '--gen-images', source / 'images', '--labels-root', LABELS,
            '--weights', weight, '--output-dir', dest, '--conf', .05, '--match-iou', .5, '--imgsz', 640]


def score(dest, kind, group, weight):
    cfg = load(dest / 'run_config.json')
    mode, source = GROUPS[group]
    expected = dict(split='val', channels=5, kpt=7, expected_mode=mode, weights=[str(weight)],
                    real_images=str((REAL / 'images').resolve()), gen_images=str((source / 'images').resolve()),
                    labels_root=str(LABELS.resolve()), zero_gen=False, zero_real=False, conf=.05, imgsz=640,
                    match_iou=.5, total_images=30, expected_count=30)
    if any(cfg.get(k) != v for k, v in expected.items()):
        raise ValueError(f'{dest} 评测配置不符')
    rows = read_csv(dest / 'per_image.csv')
    names = sorted(p.stem for p in (REAL / 'images/val').glob('*.png'))
    if len(rows) != 30 or sorted(r['image'] for r in rows) != names:
        raise ValueError(f'{dest} 逐图名单不符')
    values = []
    for row in rows:
        if row[kind + '_matched'] != 'True':
            raise ValueError(f'{dest} 漏检 {row["image"]}，保留原始记录，暂停比较')
        values.append(float(row[kind + '_nme']))
        points = [float(row[f'{kind}_k{k}_px']) for k in range(7)]
        if not all(math.isfinite(x) and x >= 0 for x in [values[-1], *points]):
            raise ValueError(f'{dest} 无效误差')
    result, = read_csv(dest / 'summary.csv')
    if (result['model'] != kind or int(result['matched']) != 30 or int(result['total']) != 30
            or not math.isclose(statistics.mean(values), float(result['nme']), abs_tol=1e-12)):
        raise ValueError(f'{dest} 汇总与逐图结果不符')
    return float(result['nme'])


def process(group, seed, fingerprint, reuse, execute):
    folder = ROOT / group / f's{seed}'
    mode, source = GROUPS[group]
    train = OLD / f'{HISTORY[group]}_s{seed}' if reuse else folder / 'train'
    meta = dict(group=group, seed=seed, mode=mode, source=str(source), train=str(train),
                reuse=reuse, fingerprint=fingerprint)
    if execute:
        folder.mkdir(parents=True, exist_ok=False)
        save(folder / 'input.json', meta)
        if not reuse:
            launch(folder / 'train.log', ['train_s8.py', '--data', CONFIG, '--weights', START,
                   '--project', folder, '--name', 'train', '--seed', seed, '--mode', mode,
                   '--gen-images', source / 'images', '--epochs', 120, '--patience', 120])
    elif load(folder / 'input.json') != meta:
        raise ValueError(f'{folder} 输入或指纹改变')
    if reuse:
        record = training_record(train, seed)
    else:
        record = training_record(train, seed, project=str(folder))
    if execute:
        save(folder / 'trained.json', record)
    elif load(folder / 'trained.json') != record:
        raise ValueError(f'{folder} 训练记录或权重改变')
    results = []
    for kind in KINDS:
        dest = folder / 'val' / kind
        weight = train / 'weights' / f'{kind}.pt'
        if execute:
            launch(folder / f'{kind}.log', evaluation(group, weight, dest))
        nme = score(dest, kind, group, weight)
        results.append(dict(group=group, seed=seed, kind=kind, reuse=reuse, nme=nme, hits=30, total=30,
                            valid_points=210, path=str(dest), sha256=record[f'weights/{kind}.pt']))
    if execute:
        save(folder / 'accepted.json', results)
    elif load(folder / 'accepted.json') != results:
        raise ValueError(f'{folder} 结果改变')
    return results


def aggregate(rows):
    groups, pairs = [], []
    for kind in KINDS:
        series = {}
        for group in GROUPS:
            runs = [r for r in rows if r['group'] == group and r['kind'] == kind]
            if sorted(r['seed'] for r in runs) != list(SEEDS):
                raise ValueError(f'{group} {kind} 种子不齐或重复')
            values = [r['nme'] for r in sorted(runs, key=lambda r: r['seed'])]
            series[group] = values
            groups.append(dict(group=group, kind=kind, mean=statistics.mean(values), std=statistics.stdev(values),
                               s0=values[0], s1=values[1], s2=values[2], hits=90, total=90, valid_points=630))
        for group, ref in [('D', 'B'), ('C', 'B'), ('B', 'A'), ('D', 'A')]:
            x, y = series[group], series[ref]
            delta = 100 * (statistics.mean(x) / statistics.mean(y) - 1)
            wins = sum(a < b for a, b in zip(x, y))
            pairs.append(dict(group=group, reference=ref, kind=kind, delta_pct=delta, wins=wins,
                              passed=wins == 3 and statistics.mean(x) <= .9 * statistics.mean(y)
                              and statistics.stdev(x) <= statistics.stdev(y),
                              **{f's{i}_delta_pct': 100 * (x[i] / y[i] - 1) for i in SEEDS}))
    return groups, pairs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('plan', 'audit', 'summary'):
        commands.add_parser(name)
    run = commands.add_parser('run')
    run.add_argument('group', choices=GROUPS)
    run.add_argument('--seed', type=int, choices=SEEDS)
    source = run.add_mutually_exclusive_group(required=True)
    source.add_argument('--reuse', action='store_true')
    source.add_argument('--train', action='store_true')
    args = parser.parse_args()
    if args.action == 'plan':
        for group, (mode, source) in GROUPS.items():
            print(group, mode, source, '历史候选', HISTORY.get(group), SEEDS, KINDS, 'val')
        return
    fingerprint = admission()
    if args.action == 'audit':
        print(json.dumps(fingerprint, indent=2))
        for prefix in HISTORY.values():
            for seed in SEEDS:
                folder = OLD / f'{prefix}_s{seed}'
                print(folder, training_record(folder, seed))
        return
    if args.action == 'run':
        if args.reuse and args.group not in HISTORY:
            parser.error('只有 A、D 可以显式复用旧权重')
        ROOT.mkdir(parents=True, exist_ok=True)
        for seed in SEEDS if args.seed is None else [args.seed]:
            print(process(args.group, seed, fingerprint, args.reuse, True))
        return
    rows = []
    for group in GROUPS:
        for seed in SEEDS:
            meta = load(ROOT / group / f's{seed}/input.json')
            rows.extend(process(group, seed, fingerprint, meta['reuse'], False))
    groups, pairs = aggregate(rows)
    dest = ROOT / 'summary'
    dest.mkdir(exist_ok=False)
    for name, data in [('runs', rows), ('groups', groups), ('pairs', pairs)]:
        write_csv(dest / f'{name}.csv', data)
    print(dest)


if __name__ == '__main__':
    main()
