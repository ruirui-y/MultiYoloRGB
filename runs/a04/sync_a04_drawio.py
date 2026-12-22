"""同步 04 图册 A04 页：
- state 行：进度计数
- r10 卡：32 组全部完成后改成「按做法汇总」一张卡（8 行），逐组明细回链 05 文档；
  未满 32 组时保持逐组列表，方便中途看进度。
幂等：整卡替换。用法：跑完 append_group_md.py 后执行，再跑 validate_drawio.py。
"""
import sys, csv, re
from xml.sax.saxutils import escape
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

REPO = Path(__file__).resolve().parents[2]
DRAWIO = REPO / 'docs' / 'drawio' / '04-第一章-实采深度实验.drawio'
A04 = REPO / 'runs' / 'a04'
S = A04 / 'summary'
PLAN = [f'{m}_{n}_{p}' for m in ('rgb', 'early', 'p4', 'gray4', 'p3', 'p5', 'all', 'gate')
        for n in ('v8', 'v11') for p in ('hand', 'abd')]
MODE_NOTE = {
    'p4': '只在 P4 接一支深度旁路',
    'gray4': 'P4 旁路改喂同帧彩色亮度（对照）',
    'p3': '只在 P3 接一支深度旁路',
    'p5': '只在 P5 接一支深度旁路',
    'all': 'P3/P4/P5 三层同时接深度旁路',
    'gate': '三层旁路 + 可学习门控',
}


def pct(x):
    v = float(x)
    return f'{v:+.2f}%' if v >= 0 else f'−{abs(v):.2f}%'


def read_groups():
    done = []
    for i, name in enumerate(PLAN, 1):
        f = A04 / name / 'group.csv'
        if not f.exists():
            continue
        rows = list(csv.DictReader(open(f, encoding='utf-8-sig')))
        pairs = []
        pf = A04 / name / 'pairs.csv'
        if pf.exists():
            pairs = list(csv.DictReader(open(pf, encoding='utf-8-sig')))
        done.append((i, name, rows[0], rows[1], pairs))
    return done


def pick(pairs, kind, prefix):
    return next((p for p in pairs if p['kind'] == kind and p['reference'].startswith(prefix + '_')), None)


def status_text(n, done):
    if n == 0:
        return '未测　｜　0 / 32 组　　0 / 96 次训练　　0 / 192 条验证记录'
    if n < 32:
        _, name, b, l, pairs = done[-1]
        eb = pick(pairs, 'best', 'early')
        rb = pick(pairs, 'best', 'rgb')
        tail = ('（纯彩色基准，无配对）' if eb is None
                else f'（对原生 RGBD {pct(eb["delta_pct"])}、对纯彩色 {pct(rb["delta_pct"])}）')
        return (f'进行中　｜　{n} / 32 组　　{3 * n} / 96 次训练　　{6 * n} / 192 条验证记录&#10;'
                f'最新 {name}：best {float(b["mean"]):.6f}　last {float(l["mean"]):.6f}{tail}')
    return '32 组完成 · 96 次训练 · 192 条验证记录<br>120 条配对中 5 条达标（best 4、last 1）'


def card_small(done, n):
    """未满 32 组：逐组一行，看进度用。"""
    rows, h = '', 24
    for i, name, b, l, pairs in done:
        eb, et = pick(pairs, 'best', 'early'), pick(pairs, 'last', 'early')
        note = ('纯彩色基准，无配对' if eb is None
                else f'对原生 RGBD best {pct(eb["delta_pct"])}（胜 {eb["wins"]}/3）')
        rows += (f'<b>{i:02d} {name}</b>｜best {float(b["mean"]):.6f}　last {float(l["mean"]):.6f}｜'
                 f'{note}<br>')
        h += 17
    return rows, h


def card_full():
    """32 组齐：按做法汇总，一张卡回答“哪一路有迹象”。"""
    pairs = list(csv.DictReader(open(S / 'pairs.csv', encoding='utf-8-sig')))
    rows, h = '', 24
    for m in ('p4', 'gray4', 'p3', 'p5', 'all', 'gate'):
        cells = []
        for kind in ('best', 'last'):
            ds = [float(p['delta_pct']) for p in pairs
                  if p['group'].startswith(m + '_') and p['kind'] == kind
                  and p['reference'].startswith('early_')]
            w = sum(int(p['wins']) for p in pairs
                    if p['group'].startswith(m + '_') and p['kind'] == kind
                    and p['reference'].startswith('early_'))
            cells.append(f'{kind} {pct(sum(ds) / len(ds))}（胜 {w}/12）')
        rows += (f'<b>{m}</b>　{MODE_NOTE[m]}<br>'
                 f'　　对原生 RGBD：{cells[0]}　{cells[1]}<br>')
        h += 34
    passed = sum(1 for p in pairs if p['passed'] == 'True')
    rows += (f'<b>判据结论</b>：120 条配对里达标 {passed} 条，全在 v11 的 best 端；'
             f'last 端 0 条达标。逐组明细见 05 文档 A04 执行回报。<br>')
    h += 34
    return rows, h


def card_final():
    """32 组齐且收口：一页回答“能不能进下一轮”。"""
    body = ('<b>A04 收口（32 组 / 96 次训练）</b><br>'
            '<b>严格四格 0/10</b>；120 条配对中 5 条单项达标（best 4、last 1），分属 4 个组合，不能拼成稳定结果。<br>'
            '96 对 best/last：last NME 更低 82 次、持平 1 次、best 更低 13 次；best 按检测 fitness 选，不能只报 best。<br>'
            'gray4 是无真实深度的灰度旁路，不能把额外通道或分支收益归因于深度；P4 对 gray4 仅 2/8 项更低。<br>'
            '线索 p3_v11_abd / all_v11_abd 未达复验严格条件；A03 0/12、A04 0/10 → <b>未发现稳定结构收益，A05 不启动</b>。<br>'
            '仅限 v8/v11、手背+腹部、既定三 seed、验证集；无独立 test 证据，不外推。详细见 docs/06、docs/07。')
    return body, 6 * 17 + 12


def main():
    done = read_groups()
    n = len(done)
    s = DRAWIO.read_text(encoding='utf-8')
    assert 'id="ch1a04"' in s

    s = re.sub(r'(<mxCell id="state" value=")[^"]*(")',
               lambda m: m.group(1) + escape(status_text(n, done)) + m.group(2), s, count=1)

    body, h = (card_final() if n >= 32 else card_small(done, n))
    if not done:
        body, h = '尚无完成组。<br>', 41
    header = '' if n >= 32 else f'<b>A04-B 汇总（{n}/32 组；负值＝比对照更好）</b><br>'
    card = ('<mxCell id="r10" value="%s" style="rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=top;'
            'spacingLeft=10;spacingTop=6;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=11;" vertex="1" parent="1">'
            '<mxGeometry x="34" y="590" width="724" height="%d" as="geometry"/></mxCell>'
            ) % (escape(header + body), h + 12)

    # 只替换 ch1a04 页；A03 页也有 r10，不能全局第一次命中。
    idx = s.find('id="ch1a04"')
    end = s.find('</diagram>', idx)
    page = s[idx:end]
    page = re.sub(r'(<mxCell id="a04result" value=")[^"]*(")',
                  lambda m: m.group(1) + escape('10 个组合 / 严格四格 0/10<br><b>5 条单项线索 · A05 不启动</b>') + m.group(2),
                  page, count=1)
    if 'id="r10"' in page:
        page = re.sub(r'<mxCell id="r10".*?</mxCell>', lambda m: card, page, count=1, flags=re.S)
    else:
        j = page.find('</root></mxGraphModel>')
        page = page[:j] + card + page[j:]
    s = s[:idx] + page + s[end:]

    DRAWIO.write_text(s, encoding='utf-8', newline='\n')
    print(f'drawio synced: {n}/32 groups, card h={h + 12}, size={DRAWIO.stat().st_size}')


if __name__ == '__main__':
    main()
