"""A03 单种子训练。仅通过 collect_a03.py 负责编排、日志和验收。"""
import argparse
import hashlib
import json
import platform
from itertools import product
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO
from ultralytics.models.yolo.pose.train import PoseTrainer

from a03_fusion import LEVELS, SOURCES, attach
from collect_a021 import DATA, REPO, SEEDS, KINDS, manifest, read_csv

ROOT = REPO / 'runs/a03'
GROUPS = ['_'.join(parts) for parts in product(LEVELS, SOURCES, DATA)]
START = {'v8': ('yolov8n', '11572c220fdfd7743fd93ddb3cbe09c3'),
         'v11': ('yolo11n', '7a251266278fca10681dade1e4a06a02')}
OPTIONS = dict(epochs=120, patience=120, batch=4, imgsz=640, device='0', deterministic=True,
               workers=0, cache=False, amp=False, save=True, plots=True, verbose=True,
               mosaic=0., mixup=0., copy_paste=0., fliplr=0., flipud=0., degrees=10.,
               translate=0.1, scale=0.2, shear=0., perspective=0., hsv_h=0., hsv_s=0.,
               hsv_v=0., lr0=0.0005, lrf=0.01, warmup_epochs=10)


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def inputs(group):
    variant, net, part = group.split('_')
    root, _, points = DATA[part]
    data = root / 'rgbd/data_rgbd.yaml'
    cfg = yaml.safe_load(data.read_text(encoding='utf-8-sig'))
    if (Path(cfg['path']).resolve() != (root / 'rgbd').resolve() or cfg['channels'] != 4
            or cfg['kpt_shape'] != [points, 3] or cfg['train'] != 'images/train' or cfg['val'] != 'images/val'):
        raise ValueError(f'划分或通道不符：{data}')
    images = list((root / 'rgbd/images/train').glob('*.png'))
    labels = list((root / 'rgbd/labels/train').glob('*.txt'))
    if len(images) != {'hand': 146, 'abd': 93}[part] or {p.stem for p in images} != {p.stem for p in labels}:
        raise ValueError(f'训练集数量或标签不符：{data}')
    manifest(part)
    prefix, expected = START[net]
    weight = REPO / 'yolo11_4ch' / f'{prefix}-pose_4ch.pt'
    if md5(weight) != expected or ultralytics.__version__ != '8.4.175':
        raise ValueError(f'检查起点或框架版本：{weight}, {ultralytics.__version__}')
    return data, weight


def trainer_for(net, variant):
    class A03Trainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            model = super().get_model(cfg, weights, verbose)
            return attach(model, net, variant)
    return A03Trainer


def train(group, seed):
    variant, net, part = group.split('_')
    data, weight = inputs(group)
    folder = ROOT / group / f's{seed}'
    folder.mkdir(parents=True, exist_ok=False)
    meta = dict(group=group, seed=seed, data=str(data), yaml_md5=md5(data), weights=str(weight),
                start_md5=md5(weight), options=OPTIONS, python=platform.python_version(), torch=str(torch.__version__),
                ultralytics=ultralytics.__version__, gpu=torch.cuda.get_device_name(0),
                code={name: md5(REPO / name) for name in ('a03_fusion.py', 'train_a03.py', 'collect_a03.py',
                                                         'collect_a021.py', 'test_all.py')})
    (folder / 'input.json').write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(meta, flush=True)
    model = YOLO(str(weight), task='pose')
    model.train(trainer=trainer_for(net, variant), data=str(data), task='pose', seed=seed,
                project=str(folder), name='train', exist_ok=False, **OPTIONS)
    actual = Path(model.trainer.save_dir).resolve()
    print('实际目录', actual, flush=True)
    if actual != (folder / 'train').resolve():
        raise RuntimeError(f'训练目录发生变化：{actual}')
    rows = read_csv(actual / 'results.csv')
    if [int(r['epoch']) for r in rows] != list(range(1, 121)):
        raise RuntimeError('未完整记录 1 至 120 轮')
    hashes = {}
    for kind in KINDS:
        path = actual / 'weights' / f'{kind}.pt'
        restored = YOLO(str(path), task='pose').model
        head = restored.model[-1]
        if head.fusion.variant != variant or tuple(head.f) != SOURCES[net] or list(head.kpt_shape) != [DATA[part][2], 3]:
            raise RuntimeError(f'模型回读不匹配：{path}')
        hashes[kind] = md5(path)
    (folder / 'trained.json').write_text(json.dumps(hashes), encoding='utf-8')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('seed', type=int, choices=SEEDS)
    args = parser.parse_args()
    train(args.group, args.seed)
