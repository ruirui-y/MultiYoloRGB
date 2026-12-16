"""只读核对第一章指定表格。按组名、部位和检查点配对，缺表也报错。"""
import argparse
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DOCS = ROOT / 'docs'
RUNS = ROOT / 'runs'


def document(number):
    path, = DOCS.glob(f'{number}-*.md')
    return path.read_text(encoding='utf-8-sig').splitlines()


def index(path, keys, count):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        rows = list(csv.DictReader(stream))
    result = {tuple(r[k] for k in keys): r for r in rows}
    if len(rows) != count or len(result) != count:
        raise ValueError(f'{path} 数量或唯一键错误')
    return result


def cells(line):
    return [x.strip().replace('−', '-').replace('`', '').replace('**', '')
            for x in line.strip().strip('|').split('|')]


def check(where, actual, expected):
    if actual != expected:
        raise ValueError(f'{where} 实际 {actual}，应为 {expected}')


def value(x):
    return f'{float(x):.6f}'


def pct(x):
    return f'{float(x):+.2f}%'


def mean_std(row, prefix=''):
    return value(row[prefix + 'mean']) + '±' + value(row[prefix + 'std'])


def history():
    d5, d6 = document('05'), document('06')
    a2 = RUNS / 'a021_val/summary'
    groups = index(a2 / 'groups.csv', ('part', 'backbone', 'mode', 'kind'), 16)
    pairs = index(a2 / 'pairs.csv', ('part', 'backbone', 'kind'), 8)
    a3 = index(RUNS / 'a03/summary/pairs.csv', ('group', 'kind'), 48)
    seen2, seen3 = set(), set()
    for number, line in enumerate(d5, 1):
        c = cells(line)
        if len(c) == 8 and c[0] in ('手背', '腹部') and c[2] in ('best', 'last'):
            part = 'hand' if c[0] == '手背' else 'abd'
            key = part, c[1], c[2]
            row = pairs[key]
            expected = [mean_std(groups[part, c[1], mode, c[2]], 'nme_') for mode in ('rgb', 'rgbd')]
            expected += [' / '.join(pct(row[f's{i}_delta_pct']) for i in range(3)),
                         pct(row['delta_pct_mean']), row['rgbd_wins'] + '/3']
            check(f'05:{number}', c[3:], expected)
            check('A02.1 重复', key in seen2, False)
            seen2.add(key)
        if len(c) == 9 and c[0].isdigit() and re.fullmatch(r'[a-z0-9]+_v(?:8|11)_(?:hand|abd)', c[1]):
            expected = []
            for kind in ('best', 'last'):
                r = a3[c[1], kind]
                expected.extend([value(r['mean']), pct(r['delta_pct']), r['wins'] + '/3'])
            expected.append(a3[c[1], 'best']['status'])
            check(f'05:{number}', c[2:], expected)
            check('A03 重复', c[1] in seen3, False)
            seen3.add(c[1])
    check('05 配对行数', (len(seen2), len(seen3)), (8, 24))
    seen6 = set()
    for number, line in enumerate(d6, 1):
        c = cells(line)
        if len(c) != 6 or c[0] not in ('best', 'last'):
            continue
        kind = c[0]
        if ' / ' in c[3]:
            r = a3['p3_v8_hand', kind]
            expected = [mean_std(r, 'base_'), mean_std(r), ' / '.join(pct(r[f's{i}_delta_pct']) for i in range(3)),
                        pct(r['delta_pct']), f"{int(r['matched']) // 3}/30，{int(r['valid_points']) // 3}/210"]
        else:
            r = a3['p4_v8_abd', kind]
            rgb = groups['abd', 'v8', 'rgb', kind]
            expected = [mean_std(rgb, 'nme_'), mean_std(r, 'base_'), mean_std(r), pct(r['delta_pct']),
                        pct(100 * (float(r['mean']) / float(rgb['nme_mean']) - 1))]
        check(f'06:{number}', c[1:], expected)
        seen6.add((r['group'], kind))
    check('06 结果行数', len(seen6), 4)
    print('05 A02.1 8 行、A03 24 行，06 两表 4 行核对通过')


def current(final):
    from a04_fusion import GROUPS, MODES, SOURCES
    from collect_a04 import accepted, comparisons, group_rows, references, verify_saved, ROOT as out
    from train_a04 import dataset_hash, check_admission
    tables = []
    for doc in ('05', '07'):
        rows = {}
        for number, line in enumerate(document(doc), 1):
            c = cells(line)
            if c[0] != 'A04结果':
                continue
            if len(c) != 8 or c[1] not in GROUPS or c[2] not in ('best', 'last'):
                raise ValueError(f'{doc}:{number} A04 表格格式错误')
            key = c[1], c[2]
            check(f'{doc} 重复', key in rows, False)
            rows[key] = c[3:]
        tables.append(rows)
    batches, data, summary, pairs = {}, {}, [], []
    for group in GROUPS:
        path = out / group
        if not (path / 'group.csv').is_file():
            if final or path.exists():
                raise ValueError(f'组尚未完成 {path}')
            continue
        part = group.split('_')[2]
        if part not in data:
            data[part] = dataset_hash(part)
            check_admission(part, data[part])
        batch = accepted(group, data[part])
        batches[group] = batch
        extra = comparisons(batch, [batches[k] for k in references(group)])
        if extra:
            verify_saved(path / 'pairs.csv', extra)
        pairs.extend(extra)
        for row in group_rows(batch):
            summary.append(row)
            key = group, row['kind']
            expected = [mean_std(row) if row['full'] else '不可排名', f"{row['matched']}/{row['total']}",
                        f"{row['valid_points']}/{row['gt_points']}"]
            for ref in ('early', 'rgb'):
                match = [p for p in extra if p['group'] == group and p['kind'] == row['kind']
                         and p['reference'].startswith(ref + '_')]
                expected.append('—' if not match else ('不可排名' if match[0]['delta_pct'] is None else pct(match[0]['delta_pct'])))
            for doc, table in zip(('05', '07'), tables):
                if doc == '05' or final or key in table:
                    check(f'{doc} {key}', table.pop(key, None), expected)
    if not batches or any(tables):
        raise ValueError('无已完成组或存在多余结果行')
    if final:
        verify_saved(out / 'summary/runs.csv', [r for batch in batches.values() for r in batch])
        verify_saved(out / 'summary/groups.csv', summary)
        verify_saved(out / 'summary/pairs.csv', pairs)
        screen = index(out / 'summary/screen.csv', ('mode', 'backbone'), 10)
        lookup = {(p['group'], p['kind'], p['reference']): p for p in pairs}
        check('配对唯一键', len(lookup), 120)
        for mode in MODES:
            if mode in ('rgb', 'early', 'gray4'):
                continue
            for net in SOURCES:
                for ref in ('early', 'rgb'):
                    passed = unranked = 0
                    for part in ('hand', 'abd'):
                        for kind in ('best', 'last'):
                            key = f'{mode}_{net}_{part}', kind, f'{ref}_{net}_{part}'
                            cell = lookup[key]
                            if cell['delta_pct'] is None:
                                unranked += 1
                            elif (cell['delta_pct'] <= -10 and cell['std'] <= cell['base_std']
                                  and all(cell[f's{i}_delta_pct'] < 0 for i in range(3))):
                                passed += 1
                    score = screen[mode, net]
                    check((mode, net, ref), (int(score[ref + '_passed']), int(score[ref + '_unranked'])),
                          (passed, unranked))
    print('A04 已核对组数', len(batches), '07 在 --final 时强制全表核对')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--a04', action='store_true')
    parser.add_argument('--final', action='store_true')
    args = parser.parse_args()
    history()
    if args.a04 or args.final:
        current(args.final)
    print('范围仅限指定结果表，不含散文、图册或历史权重指纹')
