from dataclasses import replace

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

import streamlined_kd_cifar100 as kd
from build_routing import RUNS


@pytest.mark.parametrize("a,b", [(1, 0), (0, 1), (.3, .7), (1, 1)])
def test_routing(a, b):
    x = torch.randn(6, 4, requires_grad=True)
    fc = torch.nn.Linear(4, 3)
    z = fc(x)
    out = kd.route_logits(z, x, fc, a, b)
    torch.testing.assert_close(out, z)
    args = (x, fc.weight, fc.bias)
    ref = torch.autograd.grad(z.square().sum(), args, retain_graph=True)
    actual = torch.autograd.grad(out.square().sum(), args)
    for orig, routed, scale in zip(ref, actual, (a, b, b)):
        torch.testing.assert_close(routed, orig * scale)


def test_memory():
    data = kd.IndexedTrainingSet(range(4))
    ids = torch.tensor([3, 1])
    paused, _ = data.update(ids, torch.tensor([.8, .1]))
    assert paused.tolist() == [True, False]
    paused, _ = data.update(ids.flip(0), torch.tensor([.1, -.3]))
    assert paused.tolist() == [False, True]
    paused, back = data.update(ids, torch.tensor([-.9, .5]))
    assert back.tolist() == [True, False]
    assert not data.paused[0] and not data.paused[2]


@pytest.mark.parametrize("mode", [m for _, m, _ in RUNS] + ["none"])
def test_epoch(mode, monkeypatch):
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, validation=True, kd_route=mode, lambda_bc=0.))
    model, teacher = kd.resnet20(), kd.resnet56()
    data = TensorDataset(torch.randn(16, 3, 32, 32), torch.arange(16))
    if mode in ("expiry", "instant"):
        data = kd.IndexedTrainingSet(data)
    opt = torch.optim.SGD(model.parameters(), lr=.05)
    metrics = kd.train_one_epoch(model, teacher, DataLoader(data, batch_size=8, shuffle=True), opt)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    if mode in ("expiry", "instant"):
        assert 0 <= metrics["paused"] <= 1
    elif mode != "none":
        assert 0 <= metrics["cnn_gate"] <= 1 and 0 <= metrics["fc_gate"] <= 1
        if mode == "global":
            assert metrics["cnn_gate"] == metrics["fc_gate"]
