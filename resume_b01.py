"""B01 B/C 组独立恢复入口：接管已知「收尾验证五通道崩溃」的训练现场，全部校验复用冻结版 collect_b01。

三条硬规矩：
1. 只允许 B/C，禁止碰 A/D；必须显式指定组别和单个 seed，绝不自动进入其他 seed。
2. 训练退出码 1 只有在十条准入判据全部满足时才放行（完整训练 + 权重完整 + 已 strip +
   已进入 final_eval + 已知五通道报错 + traceback 阶段匹配 + training_record 全过），
   其他任何异常、任何评测失败一律立即停止，评测绝不走训练豁免路径。
3. 不覆盖、不修补任何已有 JSON 与产物；全部动作追加写 resume_log.jsonl 留证。
"""
import argparse
import datetime
import json
import math
import subprocess
import sys
from pathlib import Path

import collect_b01 as cb

RESUME_VERSION = 'r3-2026-12-18'
# 已知收尾崩溃的报错原文（train.log 单行，见 runs/b01/B/s0/train.log:749 与
# runs/train_r2/s8_dhca_26_s0.log:744，历史同源）
KNOWN_FINAL_ERROR = ('RuntimeError: Given groups=1, weight of size [16, 5, 1, 1], '
                     'expected input[1, 4, 160, 1] to have 5 channels, but got 4 channels instead')
STRIP_MARK = 'Optimizer stripped from'
DONE_MARK = '120 epochs completed'
# 退出码记录文件：新训练结束立刻落盘，已有现场优先读它；不存在才退回证据链
EXIT_FILE = 'train_exit.json'
# 首次恢复的权重基线：写一次，之后每次比对，防止 trained.json 生成前权重被替换
BASELINE_FILE = 'weights_baseline.json'
# 历史现场（B-s0）的权重指纹证据：只有 64 位前缀来自指挥端 B01-04 回报原文，
# 仓库内没有独立的完整 SHA-256 证据文件，因此只能按前缀核对并记录这一局限
HISTORICAL_WEIGHTS = {
    ('B', 0): dict(
        best='99110b2b9b6f0fc9', last='258f628b9892361a',
        evidence='指挥端 B01-04 派单引用的历史指纹前缀（源自 B01-04 回报原文，未落盘为独立证据文件）',
        limitation='历史证据仅 64 位前缀，未覆盖完整 256 位；本轮按前缀核对，不宣称完成完整 SHA-256 校验'),
}


def script_sha():
    # 恢复脚本自身的 SHA-256，用于版本不一致检测与留证
    return cb.digest(Path(__file__))


def _log_path(root):
    return (root or cb.ROOT) / 'resume_log.jsonl'


def log_event(entry, root=None):
    # 追加写 JSONL，永不覆盖历史
    path = _log_path(root)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + '\n')


def check_version(confirm, root=None):
    # 恢复脚本版本与日志记录不一致时明确提示并停止；--confirm-version 是唯一的人工确认通道
    path = _log_path(root)
    if not path.exists():
        return
    seen = set()
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            seen.add(json.loads(line).get('script_sha256'))
    cur = script_sha()
    if seen and seen != {cur}:
        msg = (f'恢复脚本版本变化：日志记录 {sorted(v for v in seen if v)}，当前 {cur}。'
               f'为避免混用两个版本已停止；确认改动无害后用 --confirm-version 重跑。')
        if not confirm:
            raise SystemExit(msg)
        log_event(dict(script_sha256=cur, version=RESUME_VERSION,
                       event='version_change_confirmed', previous=sorted(v for v in seen if v)),
                  root)


def _load_ckpt(path):
    # 单独拆出便于单元测试替换；真实实现要求 checkpoint 含 model 键
    import torch
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    if not isinstance(ckpt, dict) or 'model' not in ckpt:
        raise ValueError(f'{path} 不是可加载的 ultralytics 权重')
    return ckpt


def results_clean(results_csv):
    # results.csv 恰为 1~120 轮，且数值指标无 NaN/Inf
    rows = cb.read_csv(results_csv)
    epochs = [int(row['epoch']) for row in rows]
    if epochs != list(range(1, 121)):
        return False, f'轮次不完整/重复/超范围：{epochs[:3]}…共{len(epochs)}行'
    for row in rows:
        for key, value in row.items():
            if key in ('epoch', 'time'):
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(number):
                return False, f'第{row["epoch"]}轮 {key}={value} 非有限值'
    return True, 'ok'


def command_matches(text, folder, seed, mode, source):
    # 训练命令回显（train.log 第一行）必须与本次冻结口径逐项一致：模式、第五路来源、seed、输出目录
    first = text.splitlines()[0] if text else ''
    for token in ('--mode', str(mode), '--gen-images', str(source / 'images'),
                  '--seed', str(seed), '--project', str(folder)):
        if token not in first:
            return False, first
    return True, first


def crash_evidence(text):
    # 已知收尾崩溃的证据链：跑满 → strip 两份权重 → 进入 final_eval → 已知五通道报错收尾 → 栈帧阶段匹配
    lines = text.splitlines()
    done = [i for i, line in enumerate(lines) if DONE_MARK in line]
    strip = [i for i, line in enumerate(lines) if STRIP_MARK in line]
    validating = [i for i, line in enumerate(lines) if line.startswith('Validating')]
    errors = [i for i, line in enumerate(lines) if KNOWN_FINAL_ERROR in line]
    stripped_files = [line for line in lines if STRIP_MARK in line]
    frames = False
    if errors:
        window = lines[max(0, errors[-1] - 60):errors[-1] + 1]
        frames = any('s8_dh_ca.py' in line and ('in forward' in line or 'in _attention' in line)
                     for line in window)
    evidence = dict(done_line=done, strip_lines=strip, validating_line=validating,
                    error_line=errors, strip_files=[f.rsplit('\\', 1)[-1] for f in stripped_files],
                    s8_frames=frames, error_is_tail=bool(errors and errors[-1] >= len(lines) - 3))
    order_ok = (len(done) == 1 and len(strip) >= 2 and validating and errors
                and done[0] < validating[-1] < errors[-1] and max(strip) < validating[-1])
    passed = order_ok and frames and evidence['error_is_tail']
    return passed, evidence


def weights_present(train_dir):
    # best/last 两份权重齐全，由 results_clean 之外的加载检查保证可加载
    missing = [kind for kind in cb.KINDS if not (train_dir / 'weights' / f'{kind}.pt').exists()]
    return not missing, missing


def admit_training(text, folder, seed, mode, source, exit_code):
    # 训练退出后的统一准入：exit 0 只查完整性，exit 1 额外要求已知收尾崩溃证据链，其他退出码不进本函数
    checks = {}
    checks['command'], checks['command_detail'] = command_matches(text, folder, seed, mode, source)
    checks['done120'] = DONE_MARK in text
    clean, detail = results_clean(folder / 'train' / 'results.csv')
    checks['results_clean'], checks['results_detail'] = clean, detail
    checks['weights'], checks['weights_missing'] = weights_present(folder / 'train')
    checks['loadable'] = all(_loadable(folder / 'train' / 'weights' / f'{kind}.pt')
                             for kind in cb.KINDS)
    checks['stripped'] = text.count(STRIP_MARK) >= 2 and all(
        f'weights\\{kind}.pt' in text or f'weights/{kind}.pt' in text for kind in cb.KINDS)
    if exit_code == 1:
        passed, evidence = crash_evidence(text)
        checks['final_eval'], checks['known_error'], checks['crash'] = (
            evidence['validating_line'] != [], evidence['error_line'] != [], passed)
    ok = all(value for key, value in checks.items() if not key.endswith('_detail')
             and key not in ('weights_missing',))
    return ok, checks


def _loadable(path):
    # 损坏权重在这里抛异常，由 admit_training 之外统一终止
    try:
        _load_ckpt(path)
        return True
    except Exception:
        return False


def stop(reason, ctx, root=None):
    # 统一停止点：先留证再退出，绝不静默
    ctx = dict(ctx, result='stopped', reason=reason)
    log_event(ctx, root)
    raise SystemExit(f'停止：{reason}（证据已写入 {_log_path(root)}）')


def write_exit(folder, group, seed, exit_code, command):
    # 新训练一结束就把真实退出码落盘：只有这个文件能证明"训练本身是否正常结束"
    record = dict(group=group, seed=seed, exit_code=exit_code,
                  command=[str(item) for item in command],
                  time=datetime.datetime.now().isoformat(timespec='seconds'),
                  source='collect_b01.launch 实际返回/抛出的退出码')
    cb.save(folder / EXIT_FILE, record)
    return record


def read_exit(folder, group, seed):
    # 已有现场优先读退出码记录；返回 (code, record, problem)，problem 非空即必须停止
    path = folder / EXIT_FILE
    if not path.exists():
        return None, None, None
    try:
        record = cb.load(path)
    except Exception as error:
        return None, None, f'解析失败：{error}'
    if not isinstance(record, dict):
        return None, None, '内容不是对象'
    for key in ('group', 'seed', 'exit_code', 'command', 'time'):
        if key not in record:
            return None, None, f'缺少字段 {key}'
    if record['group'] != group or record['seed'] != seed:
        return None, None, f'记录组别/seed 与现场不符：{record["group"]}/s{record["seed"]}'
    if not isinstance(record['exit_code'], int):
        return None, None, f'退出码类型非法：{record["exit_code"]!r}'
    return record['exit_code'], record, None


def weights_sha(train_dir):
    # best/last 两份权重的完整 SHA-256，作为基线与留证
    return {kind: cb.digest(train_dir / 'weights' / f'{kind}.pt') for kind in cb.KINDS}


def check_baseline(folder, train_dir, group, seed, ctx, root):
    # 首次恢复前先定基线：有历史前缀按前缀核对（并记局限），没有就记当前指纹为基线
    current = weights_sha(train_dir)
    path = folder / BASELINE_FILE
    if path.exists():
        base = cb.load(path)
        if base.get('sha256') != current:
            stop('权重指纹与首次恢复基线不一致（权重已被替换）', ctx, root)
        ctx['weights_baseline'] = 'reused'
        return current
    historical = HISTORICAL_WEIGHTS.get((group, seed))
    if historical:
        bad = [kind for kind in cb.KINDS if not current[kind].startswith(historical[kind])]
        if bad:
            stop(f'权重与历史指纹前缀不符：{bad}（{historical["evidence"]}）', ctx, root)
        ctx['weights_baseline'] = 'historical-prefix'
        ctx['historical_evidence'] = dict(evidence=historical['evidence'],
                                          limitation=historical['limitation'])
    else:
        ctx['weights_baseline'] = 'first-runtime'
    cb.save(path, dict(group=group, seed=seed, sha256=current,
                       source=ctx['weights_baseline'],
                       time=datetime.datetime.now().isoformat(timespec='seconds'),
                       note='首次恢复时计算的当前指纹，作为后续比对基线；不是历史记录'))
    return current


def recover(group, seed, authorize_train=False, root=None, confirm_version=False):
    # 主流程：input.json → 训练准入 → trained.json → 评测（复用或补跑）→ accepted.json
    if group not in ('B', 'C'):
        raise SystemExit('只允许恢复 B/C 组，禁止处理 A/D')
    root = root or cb.ROOT
    mode, source = cb.GROUPS[group]
    folder = root / group / f's{seed}'
    train_dir = folder / 'train'
    ctx = dict(script_sha256=script_sha(), version=RESUME_VERSION, group=group, seed=seed,
               time=datetime.datetime.now().isoformat(timespec='seconds'))

    # 1) input.json：已有必须与冻结配置+指纹逐位一致；全新 seed 必须显式授权才建
    fingerprint = cb.admission()
    meta = dict(group=group, seed=seed, mode=mode, source=str(source), train=str(train_dir),
                reuse=False, fingerprint=fingerprint)
    if (folder / 'input.json').exists():
        if cb.load(folder / 'input.json') != meta:
            stop('input.json 与冻结配置/指纹不一致', ctx, root)
        ctx['input_json'] = 'reused'
    else:
        if folder.exists():
            stop('组目录已存在但缺 input.json，属残缺现场', ctx, root)
        if not authorize_train:
            stop('全新 seed 需 --train 显式授权才会建目录并训练', ctx, root)
        folder.mkdir(parents=True)
        cb.save(folder / 'input.json', meta)
        ctx['input_json'] = 'created'

    # 2) 训练：已有现场从日志判准入（禁止重训）；缺失现场仅在 --train 下启动
    if train_dir.exists():
        log_path = folder / 'train.log'
        if not log_path.exists():
            stop('训练目录存在但缺 train.log，无法判准入', ctx, root)
        text = log_path.read_text(encoding='utf-8', errors='replace')
        code, _, problem = read_exit(folder, group, seed)
        if problem:
            stop(f'{EXIT_FILE} 不可用（{problem}），拒绝退回历史兼容路径', ctx, root)
        if code is None:
            # 历史现场（冻结版 collect_b01 启动、进程已退出）没有退出码记录：不伪造，只按证据链准入
            exit_code = '未记录（train.log 不含退出码；该训练由冻结版 collect_b01 启动，进程已退出）'
            exit_source = f'无 {EXIT_FILE}：历史现场，仅按完整已知异常证据链准入'
            ok, checks = admit_training(text, folder, seed, mode, source, 1)
        else:
            if code not in (0, 1):
                stop(f'{EXIT_FILE} 记录退出码 {code}，非已知收尾崩溃，立即停止', ctx, root)
            exit_code = code
            exit_source = f'{EXIT_FILE}（真实记录）'
            ok, checks = admit_training(text, folder, seed, mode, source, code)
        ctx.update(train='existing', exit_code=exit_code, exit_code_source=exit_source,
                   admission=checks)
        if not ok:
            stop(f'已有训练现场未通过准入判据：{checks}', ctx, root)
    else:
        if not authorize_train:
            stop('训练缺失，需 --train 显式授权启动', ctx, root)
        # 与冻结版 collect_b01.py:175-177 逐字节相同的训练命令
        cmd = ['train_s8.py', '--data', cb.CONFIG, '--weights', cb.START, '--project', folder,
               '--name', 'train', '--seed', seed, '--mode', mode,
               '--gen-images', source / 'images', '--epochs', 120, '--patience', 120]
        exit_code = 0
        try:
            cb.launch(folder / 'train.log', cmd)
        except subprocess.CalledProcessError as error:
            # 只在训练 launch 范围内捕获；真实退出码先落盘再判
            exit_code = error.returncode
        write_exit(folder, group, seed, exit_code, cmd)
        ctx['train_exit_json'] = 'created'
        if exit_code not in (0, 1):
            stop(f'训练退出码 {exit_code}，非已知收尾崩溃，立即停止', ctx, root)
        text = (folder / 'train.log').read_text(encoding='utf-8', errors='replace')
        ok, checks = admit_training(text, folder, seed, mode, source, exit_code)
        ctx.update(train='launched', exit_code=exit_code,
                   exit_code_source=f'{EXIT_FILE}（本次刚写入）',
                   admission=checks)
        ctx['command'] = [str(item) for item in cmd]
        if not ok:
            stop(f'训练未通过准入判据（退出码 {exit_code}）：{checks}', ctx, root)
    ctx['weights_sha256'] = check_baseline(folder, train_dir, group, seed, ctx, root)

    # 3) training_record：冻结版全部原有校验（轮次/args/save_dir/起点/数据/四件套指纹）
    record = cb.training_record(train_dir, seed, project=str(folder))
    if (folder / 'trained.json').exists():
        if cb.load(folder / 'trained.json') != record:
            stop('trained.json 与现有训练产物指纹不一致', ctx, root)
        ctx['trained_json'] = 'reused'
    else:
        cb.save(folder / 'trained.json', record)
        ctx['trained_json'] = 'created'

    # 4) 评测：完整则 score 校验后复用；残缺拒绝覆盖；缺失才补跑——评测异常绝不豁免
    results = []
    launched_evals = []
    for kind in cb.KINDS:
        dest = folder / 'val' / kind
        weight = train_dir / 'weights' / f'{kind}.pt'
        if dest.exists():
            needed = ('per_image.csv', 'summary.csv', 'run_config.json')
            if not all((dest / name).exists() for name in needed):
                stop(f'{dest} 为残缺评测目录，拒绝覆盖', ctx, root)
            ctx[f'eval_{kind}'] = 'reused'
        else:
            cb.launch(folder / f'{kind}.log', cb.evaluation(group, weight, dest))
            launched_evals.append(kind)
            ctx[f'eval_{kind}'] = 'launched'
        results.append(dict(group=group, seed=seed, kind=kind, reuse=False,
                            nme=cb.score(dest, kind, group, weight), hits=30, total=30,
                            valid_points=210, path=str(dest),
                            sha256=record[f'weights/{kind}.pt']))
    ctx['launched_evals'] = launched_evals

    # 5) accepted.json：不存在才生成；已存在必须与重算结果一致
    if (folder / 'accepted.json').exists():
        if cb.load(folder / 'accepted.json') != results:
            stop('accepted.json 与重算结果不一致', ctx, root)
        ctx['accepted_json'] = 'reused'
        ctx['result'] = 'already_accepted'
    else:
        cb.save(folder / 'accepted.json', results)
        ctx['accepted_json'] = 'created'
        ctx['result'] = 'accepted'
    log_event(ctx, root)
    return results


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    rec = sub.add_parser('recover', help='恢复指定组的单个 seed')
    rec.add_argument('group', choices=('B', 'C'), help='只允许 B/C，A/D 被禁止')
    rec.add_argument('--seed', type=int, required=True, choices=cb.SEEDS, help='显式指定单个 seed')
    rec.add_argument('--train', action='store_true',
                     help='显式授权：允许为缺失训练的 seed 启动训练（已有现场不受影响，绝不重训）')
    rec.add_argument('--confirm-version', action='store_true',
                     help='明确确认恢复脚本版本变化后继续（默认发现版本不一致即停止）')
    return parser


def main():
    args = build_parser().parse_args()
    check_version(args.confirm_version)
    rows = recover(args.group, args.seed, authorize_train=args.train,
                   confirm_version=args.confirm_version)
    for row in rows:
        print(row)


if __name__ == '__main__':
    main()
