"""resume_b01.py 的单元测试（unittest 版，零第三方依赖）：临时目录 + 合成产物 + mock。

覆盖派单全部场景：正常退出、已知收尾异常、中途崩溃、未知异常/其他退出码、退出码记录
损坏与不匹配、results.csv 三类损坏（NaN/Inf/-Inf）、权重缺失/损坏/模式不符/历史指纹不符、
input.json 指纹不一致、幂等重跑、评测中断后再次恢复、部分评测复用、残缺评测拒绝、
评测失败不豁免、B/C 来源正确、冻结版 process(execute=False) 可读。

约定：所有写入落在 TemporaryDirectory；真实手背数据集只读（仅取 val 文件名），
任何测试都不启动真实训练、评测或 summary。
"""
import json
import shutil
import statistics
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

import collect_b01 as cb
import resume_b01 as rb

FP = {'fake': 'fp'}


def fake_load(path):
    # 权重加载替身：b'garbage' 视为损坏，其余返回可加载的假 checkpoint
    if path.read_bytes() == b'garbage':
        raise ValueError('corrupt weights')
    return {'model': object()}


def make_results(train, epochs=None, bad=None):
    epochs = list(epochs if epochs is not None else range(1, 121))
    lines = ['epoch,time,metrics/mAP50(B),metrics/mAP50-95(B)']
    poison = {'nan': 'nan', 'inf': 'inf', '-inf': '-inf'}.get(bad)
    for epoch in epochs:
        value = poison if (poison and epoch == 50) else f'{0.9 + epoch * 0.0001:.6f}'
        lines.append(f'{epoch},12.3,0.99,{value}')
    (train / 'results.csv').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def make_log_text(folder, train, seed, source_images, *, done=True, strip=True, validating=True,
                  error=True, known=True, frames=True, mode='full'):
    parts = [f'"{sys.executable}" -u train_s8.py --data {cb.CONFIG} --weights {cb.START} '
             f'--project {folder} --name train --seed {seed} --mode {mode} '
             f'--gen-images {source_images} --epochs 120 --patience 120']
    if done:
        parts.append(f'{rb.DONE_MARK} in 0.579 hours.')
    if strip:
        parts += [f'{rb.STRIP_MARK} {train}\\weights\\last.pt, 24.9MB',
                  f'{rb.STRIP_MARK} {train}\\weights\\best.pt, 24.9MB']
    if validating:
        parts.append(f'Validating {train}\\weights\\best.pt...')
    if error:
        if frames:
            parts += ['  File "H:\\YJJ\\Yolo_RGBD\\MultiYoloRGB\\s8_dh_ca.py", line 258, in forward',
                      '  File "H:\\YJJ\\Yolo_RGBD\\MultiYoloRGB\\s8_dh_ca.py", line 236, in _attention']
        parts.append(rb.KNOWN_FINAL_ERROR if known else 'RuntimeError: something else went wrong')
    return '\n'.join(parts) + '\n'


def build_site(root, group, seed, **options):
    folder = root / group / f's{seed}'
    source = cb.GROUPS[group][1]
    train = folder / 'train'
    train.mkdir(parents=True, exist_ok=True)
    meta = dict(group=group, seed=seed, mode=cb.GROUPS[group][0], source=str(source),
                train=str(train), reuse=False, fingerprint=FP)
    (folder / 'input.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
    args = dict(cb.FIXED, close_mosaic=10, seed=seed, project=str(folder), save_dir=str(train),
                model=str(cb.START.resolve()), data=str(cb.CONFIG.resolve()))
    (train / 'args.yaml').write_text(yaml.safe_dump(args), encoding='utf-8')
    make_results(train, epochs=options.pop('results_epochs', None), bad=options.pop('bad', None))
    if options.pop('weights', True):
        (train / 'weights').mkdir(exist_ok=True)
        for kind in cb.KINDS:
            (train / 'weights' / f'{kind}.pt').write_bytes(b'weights')
    text = make_log_text(folder, train, seed, source / 'images', **options)
    (folder / 'train.log').write_text(text, encoding='utf-8')
    return folder


def write_exit_file(folder, group, seed, code, seed_field=None):
    record = dict(group=group, seed=seed if seed_field is None else seed_field, exit_code=code,
                  command=['train_s8.py'], time='2026-12-18T00:00:00')
    (folder / rb.EXIT_FILE).write_text(json.dumps(record), encoding='utf-8')


def build_real_eval_outputs(root, group, seed):
    # 构造能通过冻结版 score() 真实校验的评测产物（名单取自真实 hand_r2 val 30 张）
    _, source = cb.GROUPS[group]
    stems = sorted(p.stem for p in (cb.REAL / 'images' / 'val').glob('*.png'))
    assert len(stems) == 30
    for kind in cb.KINDS:
        dest = root / group / f's{seed}' / 'val' / kind
        dest.mkdir(parents=True)
        values = [0.01 + 0.0001 * i for i in range(30)]
        lines = ['image,' + ','.join(f'{kind}_{col}' for col in
                                     ['matched', 'nme'] + [f'k{k}_px' for k in range(7)])]
        for stem, value in zip(stems, values):
            points = ','.join(f'{1.0 + i:.3f}' for i in range(7))
            lines.append(f'{stem},True,{value:.6f},{points}')
        (dest / 'per_image.csv').write_text('\n'.join(lines) + '\n', encoding='utf-8-sig')
        mean = statistics.mean(values)
        (dest / 'summary.csv').write_text(f'model,matched,total,nme\n{kind},30,30,{mean!r}\n',
                                          encoding='utf-8-sig')
        weight = root / group / f's{seed}' / 'train' / 'weights' / f'{kind}.pt'
        cfg = dict(split='val', channels=5, kpt=7, expected_mode=cb.GROUPS[group][0],
                   weights=[str(weight)], real_images=str((cb.REAL / 'images').resolve()),
                   gen_images=str((source / 'images').resolve()),
                   labels_root=str(cb.LABELS.resolve()), zero_gen=False, zero_real=False,
                   conf=.05, imgsz=640, match_iou=.5, total_images=30, expected_count=30)
        (dest / 'run_config.json').write_text(json.dumps(cfg), encoding='utf-8')


class ResumeCase(unittest.TestCase):
    """公共夹具：临时根目录、冻结 admission 替身、权重加载替身。"""

    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.root, True)
        self.patch(cb, 'admission', lambda: FP)
        self.patch(rb, '_load_ckpt', fake_load)
        # 合成现场不沿用真实历史指纹（该场景单独开测试恢复）
        self.patch(rb, 'HISTORICAL_WEIGHTS', {})
        self.launch_calls = []
        self.patch(cb, 'launch', self.silent_launch)
        self.patch(cb, 'score', lambda dest, kind, group, weight: 0.01)

    def patch(self, target, name, new):
        patcher = mock.patch.object(target, name, new=new)
        patcher.start()
        self.addCleanup(patcher.stop)

    def silent_launch(self, log, args):
        # 训练调用只落日志（真实 launch 用 'x' 模式开日志，文件必须不存在）；
        # 评测调用顺手建齐三件套，方便走「复用」分支
        argv = [str(item) for item in args]
        self.launch_calls.append(argv)
        log.write_text('mock log', encoding='utf-8')
        if 'eval_s8.py' in argv:
            dest = Path(argv[argv.index('--output-dir') + 1])
            dest.mkdir(parents=True)
            for name in ('per_image.csv', 'summary.csv', 'run_config.json'):
                (dest / name).write_text('placeholder', encoding='utf-8')

    def last_entry(self):
        lines = (self.root / 'resume_log.jsonl').read_text(encoding='utf-8').splitlines()
        return json.loads(lines[-1])


class TestAdmission(ResumeCase):

    def test_existing_site_known_crash_accepted(self):
        # 历史现场（无 train_exit.json）：证据链完整 → 准入，退出码标「未记录」不伪造
        folder = build_site(self.root, 'B', 0)
        rows = rb.recover('B', 0, root=self.root)
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row['nme'] == 0.01 for row in rows))
        self.assertTrue((folder / 'input.json').exists())
        self.assertTrue((folder / 'trained.json').exists())
        self.assertTrue((folder / 'accepted.json').exists())
        self.assertEqual(len(self.launch_calls), 2)
        self.assertTrue(all('eval_s8.py' in cmd for cmd in self.launch_calls))
        entry = self.last_entry()
        self.assertEqual(entry['result'], 'accepted')
        self.assertTrue(entry['exit_code'].startswith('未记录'))
        self.assertIn('无 train_exit.json', entry['exit_code_source'])
        self.assertEqual(entry['weights_baseline'], 'first-runtime')

    def test_exit0_normal_completion_accepted(self):
        # 正常退出码 0：写 train_exit.json，直接完整性校验，不要求崩溃证据
        def _launch(log, args):
            argv = [str(item) for item in args]
            self.launch_calls.append(argv)
            log.write_text('mock log', encoding='utf-8')
            if 'train_s8.py' in argv:
                build_site(self.root, 'B', 1, error=False, validating=False)
            if 'eval_s8.py' in argv:
                dest = Path(argv[argv.index('--output-dir') + 1])
                dest.mkdir(parents=True)
                for name in ('per_image.csv', 'summary.csv', 'run_config.json'):
                    (dest / name).write_text('placeholder', encoding='utf-8')
        self.patch(cb, 'launch', _launch)
        rows = rb.recover('B', 1, authorize_train=True, root=self.root)
        self.assertEqual(len(rows), 2)
        self.assertTrue((self.root / 'B' / 's1' / rb.EXIT_FILE).exists())
        entry = self.last_entry()
        self.assertEqual(entry['exit_code'], 0)
        self.assertTrue(entry['admission']['command'])

    def test_existing_exit0_after_eval_interrupt_recovers(self):
        # 训练正常结束（记录 exit 0）但评测中断 → 再次恢复：不重训、不索要崩溃证据、补跑评测
        folder = build_site(self.root, 'B', 0, error=False, validating=False)
        write_exit_file(folder, 'B', 0, 0)
        rows = rb.recover('B', 0, root=self.root)
        self.assertEqual(len(rows), 2)
        self.assertFalse(any('train_s8.py' in cmd for cmd in self.launch_calls))
        self.assertEqual(len(self.launch_calls), 2)
        entry = self.last_entry()
        self.assertEqual(entry['exit_code'], 0)
        self.assertEqual(entry['train'], 'existing')
        self.assertIn('真实记录', entry['exit_code_source'])

    def test_eval_interrupted_then_recover(self):
        # 第一次评测被中断（评测进程失败）→ 现场留下 trained.json；第二次恢复补跑并成功
        folder = build_site(self.root, 'B', 0, error=False, validating=False)
        write_exit_file(folder, 'B', 0, 0)

        def _failing(log, args):
            argv = [str(item) for item in args]
            self.launch_calls.append(argv)
            if 'eval_s8.py' in argv:
                raise subprocess.CalledProcessError(2, 'eval_s8.py')
            log.write_text('mock log', encoding='utf-8')
        self.patch(cb, 'launch', _failing)
        with self.assertRaises(subprocess.CalledProcessError):
            rb.recover('B', 0, root=self.root)
        self.assertTrue((self.root / 'B' / 's0' / 'trained.json').exists())
        self.assertFalse((self.root / 'B' / 's0' / 'accepted.json').exists())
        self.patch(cb, 'launch', self.silent_launch)
        rows = rb.recover('B', 0, root=self.root)
        self.assertEqual(len(rows), 2)
        self.assertFalse(any('train_s8.py' in cmd for cmd in self.launch_calls))
        self.assertEqual(self.last_entry()['result'], 'accepted')

    def test_midway_same_error_rejected(self):
        # 训练中途出现相同错误：无 120 轮完成行、results.csv 缺轮次 → 拒绝
        build_site(self.root, 'B', 0, done=False, results_epochs=range(1, 91))
        with self.assertRaisesRegex(SystemExit, '准入'):
            rb.recover('B', 0, root=self.root)

    def test_unknown_error_rejected(self):
        build_site(self.root, 'B', 0, known=False)
        with self.assertRaisesRegex(SystemExit, '准入'):
            rb.recover('B', 0, root=self.root)

    def test_other_exit_code_rejected(self):
        # 非 0/1 退出码（如 137）→ 落盘后退即停止
        def _launch(log, args):
            raise subprocess.CalledProcessError(137, 'train_s8.py')
        self.patch(cb, 'launch', _launch)
        with self.assertRaisesRegex(SystemExit, '137'):
            rb.recover('B', 0, authorize_train=True, root=self.root)
        record = json.loads((self.root / 'B' / 's0' / rb.EXIT_FILE).read_text(encoding='utf-8'))
        self.assertEqual(record['exit_code'], 137)

    def test_results_missing_epochs_rejected(self):
        build_site(self.root, 'B', 0, results_epochs=range(1, 91))
        with self.assertRaisesRegex(SystemExit, '准入'):
            rb.recover('B', 0, root=self.root)

    def test_results_duplicate_epoch_rejected(self):
        build_site(self.root, 'B', 0, results_epochs=list(range(1, 121)) + [120])
        with self.assertRaisesRegex(SystemExit, '准入'):
            rb.recover('B', 0, root=self.root)

    def test_results_nonfinite_rejected(self):
        # NaN、Inf、-Inf 三种都必须被拒（各自一个 subTest）
        for bad in ('nan', 'inf', '-inf'):
            with self.subTest(bad=bad):
                root = Path(tempfile.mkdtemp())
                self.addCleanup(shutil.rmtree, root, True)
                build_site(root, 'B', 0, bad=bad)
                with self.assertRaisesRegex(SystemExit, '非有限值'):
                    rb.recover('B', 0, root=root)

    def test_weights_missing_rejected(self):
        build_site(self.root, 'B', 0, weights=False)
        with self.assertRaisesRegex(SystemExit, '准入'):
            rb.recover('B', 0, root=self.root)

    def test_weights_corrupt_rejected(self):
        folder = build_site(self.root, 'B', 0)
        (folder / 'train' / 'weights' / 'best.pt').write_bytes(b'garbage')
        with self.assertRaisesRegex(SystemExit, '准入'):
            rb.recover('B', 0, root=self.root)

    def test_mode_mismatch_rejected(self):
        build_site(self.root, 'B', 0, mode='nogen')
        with self.assertRaisesRegex(SystemExit, '准入'):
            rb.recover('B', 0, root=self.root)


class TestExitRecord(ResumeCase):

    def test_exit_file_corrupt_stops(self):
        # train_exit.json 存在但不可解析 → 停止，不退回历史兼容路径
        folder = build_site(self.root, 'B', 0)
        (folder / rb.EXIT_FILE).write_text('{not json', encoding='utf-8')
        with self.assertRaisesRegex(SystemExit, 'train_exit.json 不可用'):
            rb.recover('B', 0, root=self.root)

    def test_exit_file_missing_field_stops(self):
        folder = build_site(self.root, 'B', 0)
        (folder / rb.EXIT_FILE).write_text(json.dumps(dict(group='B', seed=0)),
                                           encoding='utf-8')
        with self.assertRaisesRegex(SystemExit, '缺少字段'):
            rb.recover('B', 0, root=self.root)

    def test_exit_file_seed_mismatch_stops(self):
        folder = build_site(self.root, 'B', 0)
        write_exit_file(folder, 'B', 0, 1, seed_field=2)
        with self.assertRaisesRegex(SystemExit, '与现场不符'):
            rb.recover('B', 0, root=self.root)

    def test_exit_file_other_code_stops(self):
        folder = build_site(self.root, 'B', 0)
        write_exit_file(folder, 'B', 0, 137)
        with self.assertRaisesRegex(SystemExit, '137'):
            rb.recover('B', 0, root=self.root)


class TestBaseline(ResumeCase):

    def test_historical_prefix_mismatch_stops(self):
        # 历史指定组别（B/s0）的权重前缀不符 → 拒绝评测
        self.patch(rb, 'HISTORICAL_WEIGHTS', {('B', 0): dict(
            best='99110b2b9b6f0fc9', last='258f628b9892361a',
            evidence='test evidence', limitation='test limitation')})
        build_site(self.root, 'B', 0)
        with self.assertRaisesRegex(SystemExit, '历史指纹前缀不符'):
            rb.recover('B', 0, root=self.root)
        self.assertFalse((self.root / 'B' / 's0' / 'accepted.json').exists())

    def test_historical_prefix_match_accepted_and_limited(self):
        # 前缀相符 → 准入，并在日志里如实标注局限；基线落盘为当前完整指纹
        folder = build_site(self.root, 'B', 0)
        current = rb.weights_sha(folder / 'train')
        self.patch(rb, 'HISTORICAL_WEIGHTS', {('B', 0): dict(
            best=current['best'][:16], last=current['last'][:16],
            evidence='test evidence', limitation='只核前缀')})
        rb.recover('B', 0, root=self.root)
        entry = self.last_entry()
        self.assertEqual(entry['weights_baseline'], 'historical-prefix')
        self.assertEqual(entry['historical_evidence']['limitation'], '只核前缀')
        base = json.loads((folder / rb.BASELINE_FILE).read_text(encoding='utf-8'))
        self.assertEqual(base['sha256'], current)
        self.assertIn('不是历史记录', base['note'])

    def test_baseline_reused_and_tamper_detected(self):
        # 基线已存在：权重未变 → 复用；权重被换 → 拒绝
        folder = build_site(self.root, 'B', 0)
        rb.recover('B', 0, root=self.root)
        self.patch(cb, 'launch', self.silent_launch)
        rb.recover('B', 0, root=self.root)
        self.assertEqual(self.last_entry()['weights_baseline'], 'reused')
        (folder / 'train' / 'weights' / 'best.pt').write_bytes(b'swapped')
        with self.assertRaisesRegex(SystemExit, '基线不一致'):
            rb.recover('B', 0, root=self.root)


class TestReuse(ResumeCase):

    def test_input_fingerprint_mismatch_stops(self):
        folder = build_site(self.root, 'B', 0)
        meta = dict(group='B', seed=0, mode='full', source=str(cb.REAL),
                    train=str(folder / 'train'), reuse=False, fingerprint={'tampered': 1})
        (folder / 'input.json').write_text(json.dumps(meta, ensure_ascii=False), encoding='utf-8')
        with self.assertRaisesRegex(SystemExit, 'input.json'):
            rb.recover('B', 0, root=self.root)

    def test_already_accepted_idempotent(self):
        # 已完整验收：二次调用零 launch，accepted/trained/eval 全复用；训练绝不重跑
        build_site(self.root, 'B', 0)
        rb.recover('B', 0, root=self.root)
        first = len(self.launch_calls)
        rows = rb.recover('B', 0, root=self.root)
        self.assertEqual(len(self.launch_calls), first)
        entry = self.last_entry()
        self.assertEqual(entry['result'], 'already_accepted')
        self.assertEqual(entry['accepted_json'], 'reused')
        self.assertEqual(len(rows), 2)
        self.assertFalse(any('train_s8.py' in cmd for cmd in self.launch_calls))

    def test_partial_eval_reuse(self):
        build_site(self.root, 'B', 0)
        dest = self.root / 'B' / 's0' / 'val' / 'best'
        dest.mkdir(parents=True)
        for name in ('per_image.csv', 'summary.csv', 'run_config.json'):
            (dest / name).write_text('placeholder', encoding='utf-8')
        rb.recover('B', 0, root=self.root)
        self.assertEqual(len(self.launch_calls), 1)
        self.assertTrue(self.launch_calls[0][self.launch_calls[0].index('--output-dir') + 1]
                        .endswith('last'))

    def test_incomplete_eval_rejected(self):
        build_site(self.root, 'B', 0)
        dest = self.root / 'B' / 's0' / 'val' / 'best'
        dest.mkdir(parents=True)
        (dest / 'run_config.json').write_text('{}', encoding='utf-8')
        with self.assertRaisesRegex(SystemExit, '残缺'):
            rb.recover('B', 0, root=self.root)

    def test_eval_failure_no_exemption(self):
        # 评测进程失败绝不走训练豁免：异常原样抛出，accepted.json 不落盘
        build_site(self.root, 'B', 0)

        def _launch(log, args):
            if 'eval_s8.py' in [str(item) for item in args]:
                raise subprocess.CalledProcessError(2, 'eval_s8.py')
            log.write_text('mock log', encoding='utf-8')
        self.patch(cb, 'launch', _launch)
        with self.assertRaises(subprocess.CalledProcessError):
            rb.recover('B', 0, root=self.root)
        self.assertFalse((self.root / 'B' / 's0' / 'accepted.json').exists())


class TestContract(ResumeCase):

    def test_group_ad_rejected_by_parser(self):
        for group in ('A', 'D'):
            with self.subTest(group=group):
                with self.assertRaises(SystemExit):
                    rb.build_parser().parse_args(['recover', group, '--seed', '0'])

    def test_bc_sources_correct(self):
        self.assertEqual(cb.GROUPS['B'][1], cb.REAL)
        self.assertEqual(cb.GROUPS['C'][1], cb.GEN)
        self.assertEqual(cb.GROUPS['B'][0], 'full')
        self.assertEqual(cb.GROUPS['C'][0], 'full')
        for group, expect in (('B', cb.REAL), ('C', cb.GEN)):
            with self.subTest(group=group):
                cmd = cb.evaluation(group, Path('w.pt'), Path('d'))
                self.assertEqual(cmd[cmd.index('--expect-mode') + 1], 'full')
                self.assertTrue(any(str(expect / 'images') in str(item) for item in cmd))

    def test_training_command_matches_frozen(self):
        # 新训命令必须与冻结版 collect_b01.py 的构造逐项一致（只差组别/seed/路径/第五路）
        seen = []

        def _launch(log, args):
            seen.append([str(item) for item in args])
            log.write_text('mock log', encoding='utf-8')
            build_site(self.root, 'B', 2, error=False, validating=False)
            if 'eval_s8.py' in [str(item) for item in args]:
                dest = Path(str(args[args.index('--output-dir') + 1]))
                dest.mkdir(parents=True)
                for name in ('per_image.csv', 'summary.csv', 'run_config.json'):
                    (dest / name).write_text('placeholder', encoding='utf-8')
        self.patch(cb, 'launch', _launch)
        rb.recover('B', 2, authorize_train=True, root=self.root)
        train_cmd = next(cmd for cmd in seen if 'train_s8.py' in cmd)
        expected = ['train_s8.py', '--data', str(cb.CONFIG), '--weights', str(cb.START),
                    '--project', str(self.root / 'B' / 's2'), '--name', 'train', '--seed', '2',
                    '--mode', 'full', '--gen-images', str(cb.REAL / 'images'),
                    '--epochs', '120', '--patience', '120']
        self.assertEqual(train_cmd, expected)

    def test_frozen_process_reads_resume_products(self):
        # 兼容性证明：恢复产物能被冻结版 collect_b01.process(execute=False) 原样读取并校验
        self.patch(cb, 'ROOT', self.root)
        build_site(self.root, 'B', 0)
        build_real_eval_outputs(self.root, 'B', 0)
        launched = []

        def _launch(log, args):
            launched.append([str(item) for item in args])
            raise AssertionError('完整现场不应触发 launch')
        self.patch(cb, 'launch', _launch)
        rows = rb.recover('B', 0, root=self.root)
        self.assertFalse(launched)
        outs = cb.process('B', 0, FP, False, False)
        self.assertEqual(
            [(o['group'], o['seed'], o['kind'], o['nme'], o['sha256']) for o in outs],
            [(r['group'], r['seed'], r['kind'], r['nme'], r['sha256']) for r in rows])

    def test_version_change_stops(self):
        log = self.root / 'resume_log.jsonl'
        log.write_text(json.dumps(dict(script_sha256='deadbeef', version='old')) + '\n',
                       encoding='utf-8')
        with self.assertRaisesRegex(SystemExit, '版本变化'):
            rb.check_version(confirm=False, root=self.root)
        rb.check_version(confirm=True, root=self.root)
        entry = json.loads(log.read_text(encoding='utf-8').splitlines()[-1])
        self.assertEqual(entry['event'], 'version_change_confirmed')


if __name__ == '__main__':
    unittest.main()
