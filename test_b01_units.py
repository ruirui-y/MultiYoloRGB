"""B01 合成输入与汇总检查，不读真实数据或训练权重。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np
import torch
import yaml

import collect_b01 as b
import eval_s8 as ev
import s8_dh_ca as s8


class B01Tests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.images = {}
        for source, depth in [(b.REAL, [0, 77]), (b.GEN, [12, 44]), (b.FUSED, [19, 77])]:
            folder = self.root / source.parent.name / 'val'
            folder.mkdir(parents=True)
            image = np.array([[[1, 2, 3, depth[0]], [4, 5, 6, depth[1]]]], dtype=np.uint8)
            self.assertTrue(cv2.imwrite(str(folder / 'frame.png'), image))
            self.images[source] = folder.parent
        (self.images[b.REAL] / 'val/frame.txt').touch()

    def test_paths_and_prior(self):
        real = self.images[b.REAL]
        dataset = SimpleNamespace(im_files=[real / 'val/frame.png'], imgsz=2)
        for group, expected in [('A', [0, 0]), ('B', [0, 77]), ('C', [12, 44]), ('D', [19, 77])]:
            mode, source = b.GROUPS[group]
            extra = self.images[source]
            with self.subTest(group=group), patch.object(s8, 'FUSE_IMAGES', extra), \
                    patch.object(ev, 'REAL_IMAGES', real), patch.object(ev, 'FUSE_IMAGES', extra):
                train, _, _ = s8.s8_load_image(dataset, 0)
                val, _ = ev.read_5ch('frame', 'val')
                np.testing.assert_array_equal(train, val)
                x = torch.from_numpy(train).permute(2, 0, 1).unsqueeze(0).float()
                stem = s8.CleanStemCacheWrapper(torch.nn.Identity(), mode=mode)
                self.assertTrue(torch.equal(stem(x), x[:, :4]))
                self.assertEqual(stem._depth_prior[0, :, 0].tolist(), [[0, 77], expected, [1, 0]])
                cmd = b.evaluation(group, Path('best.pt'), self.root)
                self.assertEqual(cmd[cmd.index('--split') + 1], 'val')
                self.assertEqual(cmd[cmd.index('--gen-images') + 1], source / 'images')

    def test_missing_frame(self):
        real, gen = self.images[b.REAL], self.images[b.GEN]
        self.assertEqual(ev.paired_stems(real, gen, real, 'val', 1), ['frame'])
        (gen / 'val/frame.png').unlink()
        with self.assertRaisesRegex(ValueError, 'frame'):
            ev.paired_stems(real, gen, real, 'val', 1)

    def test_invalid_fusion(self):
        real, gen, fused = [cv2.imread(str(self.images[s] / 'val/frame.png'), -1)
                            for s in (b.REAL, b.GEN, b.FUSED)]
        b.check_images(real, gen, fused, 'frame')
        fused[0, 1, 3] += 1
        with self.assertRaisesRegex(ValueError, '洞外'):
            b.check_images(real, gen, fused, 'frame')

    def make_record(self, folder, project):
        (folder / 'weights').mkdir(parents=True)
        for kind in b.KINDS:
            (folder / 'weights' / f'{kind}.pt').touch()
        b.write_csv(folder / 'results.csv', [dict(epoch=i) for i in range(1, 121)])
        args = dict(b.FIXED, seed=0, close_mosaic=10, model=str(b.START), data=str(b.CONFIG),
                    project=project, save_dir=str(folder))
        (folder / 'args.yaml').write_text(yaml.safe_dump(args), encoding='utf-8')
        return args

    def test_historical_record(self):
        folder = self.root / 's8_nogen_26_s0'
        self.make_record(folder, 'runs/train_r2')
        self.assertEqual(len(b.training_record(folder, 0)), 4)

    def test_new_record_in_run_and_summary(self):
        # 拦截启动命令，用它的实际参数构造训练产物，覆盖训练后和汇总时的两次读取。
        def fake_launch(log, cmd):
            if cmd[0] == 'train_s8.py':
                project = Path(cmd[cmd.index('--project') + 1])
                self.make_record(project / cmd[cmd.index('--name') + 1], str(project))

        with patch.object(b, 'ROOT', self.root), patch.object(b, 'launch', side_effect=fake_launch), \
                patch.object(b, 'score', return_value=.01):
            for group in ('B', 'C'):
                with self.subTest(group=group):
                    rows = b.process(group, 0, {}, reuse=False, execute=True)
                    self.assertEqual(rows, b.process(group, 0, {}, reuse=False, execute=False))

    def test_reject_wrong_or_missing_directory(self):
        folder = self.root / 'B' / 's0' / 'train'
        project = str(folder.parent)
        args = self.make_record(folder, project)
        for key, value in [('project', 'runs/train_r2'), ('project', None),
                           ('save_dir', str(self.root / 'B/s1/train')), ('save_dir', ''), ('save_dir', None)]:
            with self.subTest(key=key, value=value):
                altered = args.copy()
                if value is None:
                    del altered[key]
                else:
                    altered[key] = value
                (folder / 'args.yaml').write_text(yaml.safe_dump(altered), encoding='utf-8')
                with self.assertRaisesRegex(ValueError, key):
                    b.training_record(folder, 0, project=project)

    def test_pairing(self):
        rows = [dict(group=g, kind=k, seed=i, nme=.008 if g == 'D' else .01)
                for g in b.GROUPS for k in b.KINDS for i in (2, 0, 1)]
        groups, pairs = b.aggregate(rows)
        self.assertEqual((len(groups), len(pairs)), (8, 8))
        self.assertTrue(pairs[0]['passed'])
        self.assertAlmostEqual(pairs[0]['delta_pct'], -20)
        rows[-1]['nme'] = .011
        self.assertFalse(b.aggregate(rows)[1][4]['passed'])
        with self.assertRaises(ValueError):
            b.aggregate(rows[:-1])


if __name__ == '__main__':
    unittest.main()
