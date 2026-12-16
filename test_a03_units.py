"""仅用合成输入，检查两代、两种点数、六种结构。直接运行本文件，不启动训练器。"""
import copy
import io

import torch
from ultralytics.nn.tasks import PoseModel

from a03_fusion import LEVELS, SOURCES, attach


def check(base, net, variant, x, reference):
    model = attach(copy.deepcopy(base), net, variant)
    branch = model.model[-1].fusion
    assert set(branch.projections) == {str(i) for i in LEVELS[variant]}
    with torch.no_grad():
        first = model(x)[0]
        torch.testing.assert_close(first, reference, atol=0, rtol=0)

    # 末层初值为零，第一步只有投影应能收到梯度。打开投影后再检查上游。
    model.train()
    raw = model(x)
    raw['kpts'].square().mean().backward()
    for proj in branch.projections.values():
        assert torch.isfinite(proj.weight.grad).all() and proj.weight.grad.abs().sum() > 0
        torch.nn.init.normal_(proj.weight, std=0.05)
    model.zero_grad(set_to_none=True)
    model(x)['kpts'].square().mean().backward()
    for name, param in branch.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), name
        assert param.grad.abs().sum() > 0, name

    model.eval()
    with torch.no_grad():
        # 同一份 BN 状态直接比较两条路径，排除训练态更新造成的差异。
        head = model.model[-1]
        features = [torch.randn(2, layer[0].conv.in_channels, 16 >> i, 16 >> i)
                    for i, layer in enumerate(head.cv4)]
        empty = torch.zeros_like(x[:, 3:4])
        for i, f in enumerate(branch(features, empty)):
            assert torch.isfinite(f).all()
            if variant == 'gate' or i not in LEVELS[variant]:
                assert torch.equal(f, features[i])
        a = head.forward_head((features, empty), **head.one2many)
        b = head.forward_head((features, x[:, 3:4]), **head.one2many)
        assert not torch.equal(a['kpts'], b['kpts'])
        for field in ('boxes', 'scores'):
            assert torch.equal(a[field], b[field]) == (variant == 'pose')
        stream = io.BytesIO()
        torch.save(model, stream)
        stream.seek(0)
        restored = torch.load(stream, map_location='cpu', weights_only=False)
        torch.testing.assert_close(restored(x)[0], model(x)[0])
        assert torch.isfinite(restored(x[:, :, :96, :])[0]).all()


def main():
    torch.manual_seed(42)
    torch.set_num_threads(2)
    x = torch.rand(2, 4, 128, 128)
    x[:, 3, :32, :32] = 0
    count = 0
    for net in SOURCES:
        for points in (7, 3):
            yaml = 'yolov8n-pose.yaml' if net == 'v8' else 'yolo11n-pose.yaml'
            base = PoseModel(yaml, ch=4, nc=1, data_kpt_shape=(points, 3), verbose=False).eval()
            with torch.no_grad():
                reference = base(x)[0]
            for variant in LEVELS:
                check(base, net, variant, x, reference)
                count += 1
                print('PASS', net, points, variant, flush=True)
    print('A03 PASS', count, '/ 24')


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('不能关闭断言')
    main()
