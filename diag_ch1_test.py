"""第一章跨人 test 一次性只读摸底（diagnostic test read）。

统一调用 test_all.py 的读取/预测/匹配/NME 实现，不重写口径。
输出：
  runs/ch1_diag_test/raw/<stage>/<group>/s<seed>/...  逐权重原始证据
  runs/ch1_diag_test/last_test_summary.csv            64 组汇总
  runs/ch1_diag_test/structure_pairs.csv              A03/A04 同结构手背+腹部配对表
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import statistics as st
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import paths  # noqa: E402
import collect_a021  # noqa: E402

OUT_ROOT = REPO / 'runs' / 'ch1_diag_test'
PARTS = {
    'hand': {'root': paths.HAND_BACK_ROOT / 'datasets' / 'hand_r2', 'kpt': 7, 'test': 89},
    'abd': {'root': paths.ABDOMEN_ROOT / 'datasets' / 'abdomen_dataset', 'kpt': 3, 'test': 20},
}
SEEDS = (0, 1, 2)
NATS = ('v8', 'v11')
A03_VARIANTS = ('p3', 'p4', 'p5', 'all', 'pose', 'gate')
A04_MODES = ('rgb', 'early', 'p4', 'gray4', 'p3', 'p5', 'all', 'gate')


def build_jobs():
    jobs = []
    # A02: 2 bones * 2 parts * 2 modes * 3 seeds
    for part in ('hand', 'abd'):
        for net in NATS:
            for mode in ('rgb', 'rgbd'):
                group = f'{part}_{net}_{mode}'
                exp_ch = 3 if mode == 'rgb' else 4
                for seed in SEEDS:
                    w = collect_a021.checkpoint(group, seed, 'last')
                    jobs.append(dict(stage='A02', group=group, part=part, backbone=net,
                                     structure=mode, seed=seed, weight=str(w),
                                     expected_channels=exp_ch,
                                     out_dir=str(OUT_ROOT / 'raw' / 'A02' / group / f's{seed}')))
    # A03: 6 variants * 2 bones * 2 parts * 3 seeds
    for variant in A03_VARIANTS:
        for net in NATS:
            for part in ('hand', 'abd'):
                group = f'{variant}_{net}_{part}'
                for seed in SEEDS:
                    w = REPO / 'runs' / 'a03' / group / f's{seed}' / 'train' / 'weights' / 'last.pt'
                    jobs.append(dict(stage='A03', group=group, part=part, backbone=net,
                                     structure=variant, seed=seed, weight=str(w),
                                     expected_channels=4,
                                     out_dir=str(OUT_ROOT / 'raw' / 'A03' / group / f's{seed}')))
    # A04: 8 modes * 2 bones * 2 parts * 3 seeds
    for mode in A04_MODES:
        for net in NATS:
            for part in ('hand', 'abd'):
                group = f'{mode}_{net}_{part}'
                for seed in SEEDS:
                    w = REPO / 'runs' / 'a04' / group / f's{seed}' / 'train' / 'weights' / 'last.pt'
                    jobs.append(dict(stage='A04', group=group, part=part, backbone=net,
                                     structure=mode, seed=seed, weight=str(w),
                                     expected_channels=4,
                                     out_dir=str(OUT_ROOT / 'raw' / 'A04' / group / f's{seed}')))
    return jobs


def _valid_run(summary_path: Path, expected_total: int) -> bool:
    if not summary_path.is_file():
        return False
    try:
        rows = list(csv.DictReader(summary_path.open(encoding='utf-8-sig')))
    except Exception:
        return False
    if len(rows) != 1:
        return False
    r = rows[0]
    return int(r['total']) == expected_total and r['nme'] not in ('', None)


def run_one(job: dict) -> dict:
    """在独立 worker 中调用 test_all.main() 评测一个权重。"""
    import test_all
    import a04_fusion

    out_dir = Path(job['out_dir'])
    summary_path = out_dir / 'summary.csv'
    part = job['part']
    total = PARTS[part]['test']
    if _valid_run(summary_path, total):
        return {**job, 'status': 'skipped_existing'}

    out_dir.mkdir(parents=True, exist_ok=True)
    weight = Path(job['weight'])
    if not weight.is_file():
        return {**job, 'status': 'missing_weight'}

    orig_load = test_all.load_model
    orig_argv = sys.argv
    stage = job['stage']
    group = job['group']

    def load_checked(path):
        model, channels, head = orig_load(path)
        if stage == 'A03':
            import a03_fusion
            if not isinstance(model.model, a03_fusion.FusionModel):
                raise RuntimeError(f'A03 权重类型异常：{path} -> {type(model.model).__name__}')
            h = model.model.model[-1]
            variant, net, _ = group.split('_')
            if h.fusion.variant != variant or tuple(h.f) != a03_fusion.SOURCES[net]:
                raise RuntimeError(f'A03 权重结构不匹配：{path}')
            channels = int(model.model.model[0].conv.weight.shape[1])
            if channels != 4:
                raise RuntimeError(f'A03 conv0 通道异常：{path} -> {channels}')
        elif stage == 'A04':
            a04_fusion.check_model(model.model, group)
            channels = int(model.model.external_channels)
        else:
            if channels != job['expected_channels']:
                raise RuntimeError(f'{group} 通道异常：{path} -> {channels}, 期望 {job["expected_channels"]}')
        return model, channels, head

    try:
        test_all.load_model = load_checked
        sys.argv = [
            'test_all.py', '--split', 'test',
            '--dataset-root', str(PARTS[part]['root']),
            '--kpt', str(PARTS[part]['kpt']),
            '--conf', '0.05', '--match-iou', '0.50', '--imgsz', '640',
            '--weights', str(weight), '--output-dir', str(out_dir),
        ]
        test_all.main()
    except Exception as exc:  # noqa: BLE001
        return {**job, 'status': f'error: {type(exc).__name__}: {exc}'}
    finally:
        test_all.load_model = orig_load
        sys.argv = orig_argv
    return {**job, 'status': 'ok', 'summary': str(summary_path)}


def _num(v):
    return None if v in ('', None) else float(v)


def paired_p(a, b):
    """同 seed 配对 t 双尾 p 值；n=3，仅作参考。"""
    diffs = [x - y for x, y in zip(a, b) if x is not None and y is not None]
    n = len(diffs)
    if n < 2:
        return None
    mean = sum(diffs) / n
    var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
    if var == 0:
        return 1.0 if abs(mean) < 1e-12 else 0.0
    t = mean / math.sqrt(var / n)
    try:
        from scipy.stats import t as tdist
        return float(2 * tdist.sf(abs(t), n - 1))
    except Exception:
        # 无 scipy 时用 n=3 的精确 t 分布公式近似（df=2 时 p=1 - |t|/sqrt(t^2+2)）
        if n == 3:
            return float(1 - abs(t) / math.sqrt(t * t + 2))
        return None


def fmt(x, n=6):
    if x is None:
        return ''
    return f'{x:.{n}f}'


def pct(a, b):
    if a is None or b is None or b == 0:
        return None
    return (a / b - 1.0) * 100.0


def collect_raw():
    rows = []
    for job in build_jobs():
        out_dir = Path(job['out_dir'])
        sp = out_dir / 'summary.csv'
        if not sp.is_file():
            raise FileNotFoundError(f'缺少评测输出：{sp}')
        r = next(csv.DictReader(sp.open(encoding='utf-8-sig')))
        rows.append({
            **job,
            'matched': int(r['matched']), 'total': int(r['total']),
            'nme': _num(r['nme']), 'channels': int(r['channels']), 'head': r['head'],
            'avg_ms': _num(r.get('avg_ms')),
        })
    return rows


def aggregate(raw):
    by_group = {}
    for r in raw:
        by_group.setdefault((r['stage'], r['group']), []).append(r)
    for v in by_group.values():
        v.sort(key=lambda x: x['seed'])

    def group_stats(stage, group):
        rs = {r['seed']: r for r in by_group[(stage, group)]}
        return rs

    # baseline lookup: A02 last means and stds by (part, net, mode)
    base = {}
    for part in ('hand', 'abd'):
        for net in NATS:
            for mode in ('rgb', 'rgbd'):
                g = f'{part}_{net}_{mode}'
                rs = [by_group[('A02', g)][i] for i in SEEDS]
                nme = [r['nme'] for r in rs]
                base[(part, net, mode)] = dict(
                    mean=sum(nme) / 3.0,
                    std=st.stdev(nme) if all(x is not None for x in nme) else None,
                    seeds=nme,
                )

    out = []
    for (stage, group), rs in sorted(by_group.items()):
        rs = sorted(rs, key=lambda x: x['seed'])
        assert [r['seed'] for r in rs] == list(SEEDS)
        nmes = [r['nme'] for r in rs]
        matched = [r['matched'] for r in rs]
        total = rs[0]['total']
        full = all(m == total for m in matched) and all(x is not None for x in nmes)
        mean = sum(nmes) / 3.0 if all(x is not None for x in nmes) else None
        std = st.stdev(nmes) if full else None
        part, net, structure = rs[0]['part'], rs[0]['backbone'], rs[0]['structure']
        b_rgb = base[(part, net, 'rgb')]
        b_rgbd = base[(part, net, 'rgbd')]
        delta_rgb = pct(mean, b_rgb['mean']) if mean is not None else None
        delta_rgbd = pct(mean, b_rgbd['mean']) if mean is not None else None
        wins_rgb = sum(1 for a, b in zip(nmes, b_rgb['seeds']) if a is not None and b is not None and a < b)
        wins_rgbd = sum(1 for a, b in zip(nmes, b_rgbd['seeds']) if a is not None and b is not None and a < b)
        out.append(dict(
            stage=stage, group=group, part=part, backbone=net, structure=structure,
            seed0_nme=fmt(nmes[0]), seed1_nme=fmt(nmes[1]), seed2_nme=fmt(nmes[2]),
            seed0_hits=matched[0], seed1_hits=matched[1], seed2_hits=matched[2],
            total_frames=total, full_hits=full,
            mean_nme=fmt(mean), std_nme=fmt(std),
            rgb_mean=fmt(b_rgb['mean']), rgb_std=fmt(b_rgb['std']),
            rgbd_mean=fmt(b_rgbd['mean']), rgbd_std=fmt(b_rgbd['std']),
            delta_vs_rgb_pct=fmt(delta_rgb, 2), delta_vs_rgbd_pct=fmt(delta_rgbd, 2),
            wins_vs_rgb=f'{wins_rgb}/3', wins_vs_rgbd=f'{wins_rgbd}/3',
            p_vs_rgb_seed=fmt(paired_p(nmes, b_rgb['seeds'])),
            p_vs_rgbd_seed=fmt(paired_p(nmes, b_rgbd['seeds'])),
            std_change_vs_rgbd_pct=fmt(pct(std, b_rgbd['std']), 2) if std is not None and b_rgbd['std'] else '',
            std_change_vs_rgb_pct=fmt(pct(std, b_rgb['std']), 2) if std is not None and b_rgb['std'] else '',
            raw_s0=rs[0]['out_dir'] + '/summary.csv',
            raw_s1=rs[1]['out_dir'] + '/summary.csv',
            raw_s2=rs[2]['out_dir'] + '/summary.csv',
        ))
    return out, base


def pair_structures(summary_rows):
    idx = {(r['stage'], r['group']): r for r in summary_rows}
    base = {}
    for r in summary_rows:
        if r['stage'] == 'A02':
            base[(r['part'], r['backbone'], r['structure'])] = r
    pairs = []
    for stage, structures in (('A03', A03_VARIANTS), ('A04', A04_MODES)):
        for net in NATS:
            for structure in structures:
                h = idx.get((stage, f'{structure}_{net}_hand'))
                a = idx.get((stage, f'{structure}_{net}_abd'))
                if h is None or a is None:
                    continue

                def val(row, col):
                    return None if row[col] in ('', None) else float(row[col])

                hand_d_rgbd = val(h, 'delta_vs_rgbd_pct')
                abd_d_rgbd = val(a, 'delta_vs_rgbd_pct')
                hand_d_rgb = val(h, 'delta_vs_rgb_pct')
                abd_d_rgb = val(a, 'delta_vs_rgb_pct')
                both_rgbd = (hand_d_rgbd is not None and abd_d_rgbd is not None
                             and hand_d_rgbd < 0 and abd_d_rgbd < 0)
                both_rgb = (hand_d_rgb is not None and abd_d_rgb is not None
                            and hand_d_rgb < 0 and abd_d_rgb < 0)
                mean_d = ((hand_d_rgbd or 0) + (abd_d_rgbd or 0)) / 2.0 if (hand_d_rgbd is not None and abd_d_rgbd is not None) else None
                pairs.append(dict(
                    stage=stage, structure=structure, backbone=net,
                    hand_delta_vs_rgbd_pct=fmt(hand_d_rgbd, 2),
                    hand_delta_vs_rgb_pct=fmt(hand_d_rgb, 2),
                    hand_wins_vs_rgbd=h['wins_vs_rgbd'], hand_wins_vs_rgb=h['wins_vs_rgb'],
                    abd_delta_vs_rgbd_pct=fmt(abd_d_rgbd, 2),
                    abd_delta_vs_rgb_pct=fmt(abd_d_rgb, 2),
                    abd_wins_vs_rgbd=a['wins_vs_rgbd'], abd_wins_vs_rgb=a['wins_vs_rgb'],
                    mean_delta_vs_rgbd_pct=fmt(mean_d, 2),
                    both_better_rgbd=both_rgbd, both_better_rgb=both_rgb,
                    hand_nme=h['mean_nme'], hand_std=h['std_nme'],
                    hand_rgbd_mean=base[('hand', net, 'rgbd')]['mean_nme'],
                    hand_rgbd_std=base[('hand', net, 'rgbd')]['std_nme'],
                    abd_nme=a['mean_nme'], abd_std=a['std_nme'],
                    abd_rgbd_mean=base[('abd', net, 'rgbd')]['mean_nme'],
                    abd_rgbd_std=base[('abd', net, 'rgbd')]['std_nme'],
                    hand_p_vs_rgbd_seed=h['p_vs_rgbd_seed'],
                    abd_p_vs_rgbd_seed=a['p_vs_rgbd_seed'],
                    hand_p_vs_rgb_seed=h['p_vs_rgb_seed'],
                    abd_p_vs_rgb_seed=a['p_vs_rgb_seed'],
                    hand_std_change_pct=h['std_change_vs_rgbd_pct'],
                    abd_std_change_pct=a['std_change_vs_rgbd_pct'],
                    hand_hits=f"{h['seed0_hits']},{h['seed1_hits']},{h['seed2_hits']}",
                    abd_hits=f"{a['seed0_hits']},{a['seed1_hits']},{a['seed2_hits']}",
                    hand_full_hits=h['full_hits'], abd_full_hits=a['full_hits'],
                ))
    # 双赢优先，其次按手背+腹部平均 Δ% 排序
    pairs.sort(key=lambda r: (not r['both_better_rgbd'],
                              float(r['mean_delta_vs_rgbd_pct']) if r['mean_delta_vs_rgbd_pct'] != '' else 999))
    return pairs


def write_csv(path, rows, fieldnames=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = list(rows[0].keys()) if rows else []
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--aggregate-only', action='store_true')
    ap.add_argument('--force', action='store_true', help='忽略已有输出重跑全部')
    args = ap.parse_args()
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))

    if args.force:
        import shutil
        if (OUT_ROOT / 'raw').exists():
            shutil.rmtree(OUT_ROOT / 'raw')

    jobs = build_jobs()
    print(f'jobs={len(jobs)} workers={args.workers}', flush=True)
    missing = [j['weight'] for j in jobs if not Path(j['weight']).is_file()]
    print(f'missing_weights={len(missing)}', flush=True)
    for m in missing[:10]:
        print('  MISSING', m, flush=True)

    if not args.aggregate_only:
        started = time.time()
        with mp.Pool(args.workers) as pool:
            for i, res in enumerate(pool.imap_unordered(run_one, jobs, chunksize=1), 1):
                if i % 8 == 0 or i == len(jobs) or res.get('status') not in ('ok', 'skipped_existing'):
                    print(f'[{i}/{len(jobs)}] {res["stage"]} {res["group"]} s{res["seed"]} -> {res.get("status")} '
                          f'{time.time()-started:.1f}s', flush=True)

    raw = collect_raw()
    summary, base = aggregate(raw)
    summary_fields = ['stage', 'group', 'part', 'backbone', 'structure',
                      'seed0_nme', 'seed1_nme', 'seed2_nme',
                      'seed0_hits', 'seed1_hits', 'seed2_hits', 'total_frames', 'full_hits',
                      'mean_nme', 'std_nme',
                      'rgb_mean', 'rgb_std', 'rgbd_mean', 'rgbd_std',
                      'delta_vs_rgb_pct', 'delta_vs_rgbd_pct',
                      'wins_vs_rgb', 'wins_vs_rgbd',
                      'p_vs_rgb_seed', 'p_vs_rgbd_seed',
                      'std_change_vs_rgbd_pct', 'std_change_vs_rgb_pct',
                      'raw_s0', 'raw_s1', 'raw_s2']
    write_csv(OUT_ROOT / 'last_test_summary.csv', summary, summary_fields)
    pairs = pair_structures(summary)
    write_csv(OUT_ROOT / 'structure_pairs.csv', pairs)

    incomplete = [r for r in summary if not r['full_hits']]
    print('\n' + '=' * 100)
    print(f'groups={len(summary)} incomplete_hits={len(incomplete)}')
    for r in incomplete:
        print('  INCOMPLETE', r['stage'], r['group'], r['seed0_hits'], r['seed1_hits'], r['seed2_hits'], '/', r['total_frames'])
    print('\nA02 baseline:')
    for r in summary:
        if r['stage'] == 'A02':
            print(f"{r['group']:16s} nme={r['mean_nme']} std={r['std_nme']} hits={r['seed0_hits']},{r['seed1_hits']},{r['seed2_hits']} "
                  f"Δrgb={r['delta_vs_rgb_pct']}% Δrgbd={r['delta_vs_rgbd_pct']}%")
    print('\nStructure pairs top 8 (double-win first):')
    for r in pairs[:8]:
        print(f"{r['stage']} {r['structure']:5s}_{r['backbone']}: handΔ={r['hand_delta_vs_rgbd_pct']}% abdΔ={r['abd_delta_vs_rgbd_pct']}% "
              f"mean={r['mean_delta_vs_rgbd_pct']}% both_rgbd={r['both_better_rgbd']} both_rgb={r['both_better_rgb']}")
    print('\nfiles:')
    print(' ', OUT_ROOT / 'last_test_summary.csv')
    print(' ', OUT_ROOT / 'structure_pairs.csv')


if __name__ == '__main__':
    main()
