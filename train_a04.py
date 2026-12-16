"""A04 单次训练，外层由 collect_a04.py 记录命令和退出状态。"""
import argparse
import copy
import hashlib
import json
import platform
from pathlib import Path

import torch
from ultralytics import YOLO, __version__
from ultralytics.models.yolo.pose.train import PoseTrainer
from ultralytics.nn.tasks import PoseModel

from a04_fusion import GROUPS, attach, check_model
from collect_a021 import REPO, DATA, KINDS, SEEDS, read_csv
from train_a03 import OPTIONS, START, inputs, md5

ROOT = REPO / 'runs/a04'
RGB = {'v8': 'fce9c3a495cc42f597c8191798b1445b', 'v11': '475cd7f66ff9f02e47cf6546bcab42a7'}
FILES = ('a04_fusion.py', 'train_a04.py', 'collect_a04.py', 'test_a04_units.py',
         'train_a03.py', 'a03_fusion.py', 'collect_a021.py', 'test_all.py', 'paths.py')


def fingerprint():
    return {name: md5(REPO / name) for name in FILES}


def starts(group):
    _, net, _ = group.split('_')
    data, four = inputs(group)
    three = REPO / 'weights' / f'{START[net][0]}-pose.pt'
    if md5(three) != RGB[net]:
        raise ValueError(f'官方彩色起点指纹不符 {three}')
    return data, three, four


def dataset_hash(part):
    """只读取 train 与 val，拒绝额外图片、缺标签、同名缓存或跨划分重名。"""
    root, count, _ = DATA[part]
    folder = root / 'rgbd'
    seen = set()
    digest = hashlib.sha256()
    for split, size in (('train', {'hand': 146, 'abd': 93}[part]), ('val', count)):
        images = sorted(p for p in (folder / 'images' / split).iterdir() if p.is_file())
        if len(images) != size or any(p.suffix.lower() != '.png' for p in images):
            raise ValueError(f'{part} {split} 需要 {size} 张 PNG，检查缓存和其他文件')
        for p in images:
            if p.stem in seen:
                raise ValueError(f'重复帧 {p}')
            seen.add(p.stem)
            label = folder / 'labels' / split / (p.stem + '.txt')
            digest.update(f'{split}/{p.name}:{md5(p)}:{md5(label)}\n'.encode())
    return digest.hexdigest()


def save_json(path, value):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def metadata(group, seed, digest):
    mode, net, part = group.split('_')
    data, three, four = starts(group)
    weight = four if mode == 'early' else three
    return dict(group=group, seed=seed, data=str(data), yaml_md5=md5(data), dataset_sha256=digest,
                weights=str(weight), start_md5=md5(weight), options=OPTIONS, code=fingerprint(),
                python=platform.python_version(), torch=str(torch.__version__), ultralytics=__version__)


def build(cfg, weights, points, net, mode, verbose=False):
    # 训练器的数据通道固定 4，先按预训练主干的真实通道重建并迁移，再公开外部通道。
    channels = 4 if mode == 'early' else 3
    cfg = copy.deepcopy(cfg)
    if isinstance(cfg, dict):
        cfg['channels'] = channels
    model = PoseModel(cfg, nc=1, ch=channels, data_kpt_shape=[points, 3], verbose=verbose)
    if weights is None:
        raise ValueError('不允许随机主干代替指定起点')
    model.load(weights, verbose=verbose)
    first = model.model[0].conv.weight
    if not torch.equal(first, weights.model[0].conv.weight.to(first)):
        raise ValueError('首层预训练权重未完整迁移')
    return attach(model, net, mode)


def trainer_for(net, mode):
    class A04Trainer(PoseTrainer):
        def get_model(self, cfg=None, weights=None, verbose=True):
            if self.data['channels'] != 4 or self.data['nc'] != 1:
                raise ValueError('只支持单类别四通道数据')
            model = build(cfg, weights, self.data['kpt_shape'][0], net, mode, verbose)
            return self.set_model_names_for_load(model)
    return A04Trainer


def train(group, seed):
    mode, net, part = group.split('_')
    folder = ROOT / group / f's{seed}'
    digest = dataset_hash(part)
    check_admission(part, digest)
    meta = metadata(group, seed, digest)
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / 'input.json', dict(meta, gpu=torch.cuda.get_device_name(0)))
    print(meta, flush=True)
    model = YOLO(meta['weights'], task='pose')
    model.train(trainer=trainer_for(net, mode), data=meta['data'], task='pose', seed=seed,
                project=str(folder), name='train', exist_ok=False, **OPTIONS)
    actual = Path(model.trainer.save_dir).resolve()
    print('实际训练目录', actual, flush=True)
    if actual != (folder / 'train').resolve():
        raise RuntimeError('训练目录发生变化')
    if [int(r['epoch']) for r in read_csv(actual / 'results.csv')] != list(range(1, 121)):
        raise RuntimeError('轮次不连续')
    hashes = {}
    for kind in KINDS:
        path = actual / 'weights' / f'{kind}.pt'
        check_model(YOLO(str(path), task='pose').model, group)
        hashes[kind] = md5(path)
    save_json(folder / 'trained.json', hashes)


def check_admission(part, digest):
    record = json.loads((ROOT / 'admission.json').read_text(encoding='utf-8'))
    if record['groups'] != list(GROUPS) or record['code'] != fingerprint() or record['data'][part] != digest:
        raise RuntimeError('准入记录与代码、矩阵或数据不一致')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('seed', choices=SEEDS, type=int)
    args = parser.parse_args()
    train(args.group, args.seed)
