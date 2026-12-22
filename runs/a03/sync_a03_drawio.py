"""A03-B 每组完成后同步 04-第一章-实采深度实验.drawio 的 A03-结构筛选计划页：
- 更新 s3 状态行（进度计数 + 最新组一行结论）
- 重建 r10 累计进度卡（每个已完成组一行，数据全部读自 runs/a03/<组>/group.csv）
幂等：每次整卡替换，可重复执行。用法：append_group_md.py 之后跑一次，再跑 validate_drawio.py。
"""
import sys, csv, re
from xml.sax.saxutils import escape
from pathlib import Path
sys.stdout.reconfigure(encoding='utf-8')

REPO = Path(__file__).resolve().parents[2]
DRAWIO = REPO / 'docs' / 'drawio' / '04-第一章-实采深度实验.drawio'
A03 = REPO / 'runs' / 'a03'
PLAN = ['p3_v8_hand', 'p3_v8_abd', 'p3_v11_hand', 'p3_v11_abd',
        'p4_v8_hand', 'p4_v8_abd', 'p4_v11_hand', 'p4_v11_abd',
        'p5_v8_hand', 'p5_v8_abd', 'p5_v11_hand', 'p5_v11_abd',
        'all_v8_hand', 'all_v8_abd', 'all_v11_hand', 'all_v11_abd',
        'pose_v8_hand', 'pose_v8_abd', 'pose_v11_hand', 'pose_v11_abd',
        'gate_v8_hand', 'gate_v8_abd', 'gate_v11_hand', 'gate_v11_abd']


def pct(x):
    v = float(x)
    return f'+{v:.2f}%' if v >= 0 else f'−{abs(v):.2f}%'


def read_groups():
    done = []
    for i, name in enumerate(PLAN, 1):
        f = A03 / name / 'group.csv'
        if not f.exists():
            continue
        rows = list(csv.DictReader(open(f, encoding='utf-8-sig')))
        done.append((i, name, rows[0], rows[1]))
    return done


def main():
    done = read_groups()
    n = len(done)
    s = DRAWIO.read_text(encoding='utf-8')
    assert 'id="ch1a03"' in s

    # 1) s3 状态行
    if n == 0:
        status = '状态：U 通过 24/24；首组未跑｜第一章只用 v8/v11 + 实采 RGBD'
    elif n < 24:
        i, name, b, l = done[-1]
        status = (f'状态：U 通过 24/24；A03-B 进行中 {n}/24 组完成（最新 {name}：best {pct(b["delta_pct"])} / '
                  f'last {pct(l["delta_pct"])}）｜第一章只用 v8/v11 + 实采 RGBD')
    else:
        status = '状态：已收口（2026-12-22）：24/24 组完成｜严格四格 0/12 · A05 不启动｜仅验证集'
    s = re.sub(r'(id="s3" value=")[^"]*(")', lambda m: m.group(1) + escape(status) + m.group(2), s, count=1)

    # 2) r10 卡（只替换 ch1a03 页，避免误伤 A04 页）
    idx = s.find('id="ch1a03"')
    end = s.find('</diagram>', idx)
    page = s[idx:end]
    if n == 24:
        body = ('<b>A03 收口（24 组 / 72 次训练；负值＝比原生 RGBD 更好）</b><br>'
                '<b>严格四格 0/12</b>；唯一单项达标 <b>p4_v8_abd</b>：best −39.67%、last −12.18%（均 3/3 胜）。<br>'
                '但对纯 RGB +1.18% / +1.81% 且手背同结构未过；保留为线索，不能升级为结构结论。<br>'
                '其余组合均未同时满足“手背+腹部 × best/last”四格严格规则；A05 不启动。<br>'
                '仅限 v8/v11、hand_r2 与 abdomen_dataset、既定三 seed、验证集；无独立 test 证据，不外推。')
        card = ('<mxCell id="r10" value="%s" style="rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=top;'
                'spacingLeft=10;spacingTop=6;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=11;" vertex="1" parent="1">'
                '<mxGeometry x="34" y="590" width="724" height="160" as="geometry"/></mxCell>'
                ) % escape(body)
    else:
        rows_html = ''
        h = 24
        for i, name, b, l in done:
            rows_html += (f'<b>{i:02d} {name}</b>｜best {pct(b["delta_pct"])}（胜 {b["wins"]}/3，{b["status"]}）｜'
                          f'last {pct(l["delta_pct"])}（胜 {l["wins"]}/3，{l["status"]}）<br>')
            h += 17
        if not done:
            rows_html += '尚无完成组。<br>'
            h += 17
        rows_html += '命中与有效点逐组核对见 05 文档；逐 seed 数字不进本页。<br>'
        h += 17
        card = ('<mxCell id="r10" value="%s" style="rounded=1;whiteSpace=wrap;html=1;align=left;verticalAlign=top;'
                'spacingLeft=10;spacingTop=6;fillColor=#d5e8d4;strokeColor=#82b366;fontSize=11;" vertex="1" parent="1">'
                '<mxGeometry x="40" y="475" width="720" height="%d" as="geometry"/></mxCell>'
                ) % (escape(f'<b>A03-B 进度（{n}/24 组完成）</b><br>' + rows_html), h + 12)

    if 'id="r10"' in page:
        page = re.sub(r'<mxCell id="r10".*?</mxCell>', lambda m: card, page, count=1, flags=re.S)
    else:
        j = page.find('</root></mxGraphModel>')
        page = page[:j] + card + page[j:]
    s = s[:idx] + page + s[end:]

    DRAWIO.write_text(s, encoding='utf-8', newline='\n')
    print(f'drawio synced: {n}/24 groups, card h={160 if n == 24 else h + 12}, size={DRAWIO.stat().st_size}')


if __name__ == '__main__':
    main()
