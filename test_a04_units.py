"""A04-U，CPU 准入检查。使用本地起点、合成张量和 train/val 实图，不优化参数。"""
import io
from types import SimpleNamespace

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.data.augment import Format
from ultralytics.engine.predictor import BasePredictor
from ultralytics.utils.patches import imread
import cv2

from a04_fusion import MODES, GROUPS, SOURCES, check_model, split_input
from train_a04 import DATA, ROOT, build, dataset_hash, fingerprint, save_json, starts
from test_all import read_image


def pixels(image):
    # 固定几何，分别走训练格式化和独立预测的颜色处理。完整加载器另由首组验收。
    assert image.dtype == np.uint8 and image.shape[2] == 4
    expected = torch.from_numpy(image.copy()).permute(2, 0, 1)[None].float() / 255
    proxy = SimpleNamespace(device=torch.device('cpu'), model=SimpleNamespace(fp16=False),
                            pre_transform=list)
    pred = BasePredictor.preprocess(proxy, [image])
    for actual in (pred, Format(bgr=0)._format_img(image)[None].float() / 255):
        assert torch.equal(expected, actual)
        for mode in MODES:
            main, side = split_input(actual, mode)
            assert torch.equal(main[:, :3], expected[:, [2, 1, 0]])
            if mode == 'early':
                assert torch.equal(main[:, 3:], expected[:, 3:]) and side is None
            elif mode == 'rgb':
                assert side is None
            elif mode == 'gray4':
                torch.testing.assert_close(side[:, 0], sum(main[:, i] * w for i, w in enumerate((.299, .587, .114))))
            else:
                assert torch.equal(side, expected[:, 3:])


def check_inputs(part):
    root, _, _ = DATA[part]
    for split in ('train', 'val'):
        path = sorted((root / 'rgbd/images' / split).glob('*.png'))[0]
        image = read_image(path, 4)
        assert np.array_equal(image, imread(str(path), flags=cv2.IMREAD_UNCHANGED))
        pixels(image)
        print('PNG PASS', path)
    return dataset_hash(part)


def check_start(net):
    _, three, four = starts(f'rgb_{net}_hand')
    rgb, early = [YOLO(str(p), task='pose').model.cpu().float() for p in (three, four)]
    w, expanded = [m.model[0].conv.weight.detach() for m in (rgb, early)]
    torch.testing.assert_close(expanded[:, :3], w, atol=0, rtol=0)
    # 旧权重可能为半精度保存，允许一次 FP16 舍入。
    target = w.mean(1, keepdim=True)
    if not torch.equal(expanded[:, 3:], target):
        torch.testing.assert_close(expanded[:, 3:], target.half().float(), atol=0, rtol=0)
    print('START PASS', net)
    return rgb, early


def check_group(net, part, sources, x):
    baseline = None
    counts = {}
    for mode in MODES:
        name = f'{mode}_{net}_{part}'
        source = sources[int(mode == 'early')]
        torch.manual_seed(42)
        model = build(source.yaml, source, DATA[part][2], net, mode).eval()
        check_model(model, name)
        counts[mode] = sum(p.numel() for p in model.parameters())
        with torch.no_grad():
            if mode == 'rgb':
                baseline = model
                reference = baseline(x)[0]
            if mode != 'early':
                current = model.state_dict()
                for key, value in baseline.state_dict().items():
                    assert torch.equal(current[key], value), key
                torch.testing.assert_close(model(x)[0], reference, atol=0, rtol=0)
        branch = getattr(model.model[-1], 'fusion', None)
        if branch is not None:
            model.train()
            model(x)['kpts'].square().mean().backward()
            for proj in branch.projections.values():
                grad = proj.weight.grad
                assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0
                torch.nn.init.normal_(proj.weight, std=0.05)
            model.zero_grad(set_to_none=True)
            model(x)['kpts'].square().mean().backward()
            for key, param in branch.named_parameters():
                assert param.grad is not None and torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0, key
            model.zero_grad(set_to_none=True)
            model.eval()
        with torch.no_grad():
            changed = x.clone()
            changed[:, 3] = 0
            full = model(x)[0]
            empty = model(changed)[0]
            assert torch.isfinite(full).all() and torch.isfinite(empty).all()
            assert torch.equal(full, empty) == (mode in ('rgb', 'gray4')), name
            buf = io.BytesIO()
            torch.save(model, buf)
            buf.seek(0)
            restored = torch.load(buf, map_location='cpu', weights_only=False)
            check_model(restored, name)
            torch.testing.assert_close(restored(x)[0], full)
            assert torch.isfinite(restored(x[:, :, :96, :])[0]).all()
        print('PASS', name, counts[mode], flush=True)
    assert counts['p4'] == counts['gray4']


def main():
    if not __debug__:
        raise RuntimeError('请启用断言')
    torch.set_num_threads(2)
    torch.manual_seed(7)
    assert len(set(GROUPS)) == 32
    pixels(np.full((16, 16, 4), [11, 49, 173, 219], dtype=np.uint8))
    data = {part: check_inputs(part) for part in DATA}
    x = torch.rand(2, 4, 128, 128)
    x[:, 3, :32, :32] = 0
    for net in SOURCES:
        sources = check_start(net)
        for part in DATA:
            check_group(net, part, sources, x)
    ROOT.mkdir(parents=True, exist_ok=True)
    record = dict(groups=list(GROUPS), code=fingerprint(), data=data)
    dest = ROOT / 'admission.json'
    if dest.exists():
        import json
        if json.loads(dest.read_text(encoding='utf-8')) != record:
            raise RuntimeError('已有不同版本的准入记录，请保留现场')
    else:
        save_json(dest, record)
    print('A04 PASS 32 / 32')


if __name__ == '__main__':
    main()
