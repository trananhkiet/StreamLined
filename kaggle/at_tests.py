import pytest
import torch
import streamlined_kd_cifar100 as kd


def test_at_maps_and_grad():
    x = torch.randn(3, 3, 32, 32)
    student = kd.resnet20().eval()
    logits, sm = student(x, True)
    _, tm = kd.resnet56().eval()(x, True)
    torch.testing.assert_close(logits, student(x))
    assert kd.attention_transfer(sm, sm).item() == 0
    loss = kd.attention_transfer(sm, tm)
    assert torch.isfinite(loss) and loss > 0
    loss.backward()
    assert student.layer3[-1].conv2.weight.grad.norm() > 0
    assert student.fc.weight.grad is None
    assert all(t.grad_fn is not None for t in tm)
    with pytest.raises(ValueError):
        kd.attention_transfer(sm, tm[::-1])


def test_at_scale_invariance():
    maps = [torch.randn(2, 5, n, n) for n in (32, 16, 8)]
    targets = [(m * 3).requires_grad_() for m in maps]
    maps[0].requires_grad_()
    loss = kd.attention_transfer(maps, targets)
    assert loss < 1e-10
    loss.backward()
    assert all(t.grad is None for t in targets)
