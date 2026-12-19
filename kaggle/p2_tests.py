from dataclasses import replace
import pytest
import torch
import streamlined_kd_cifar100 as kd


@pytest.mark.parametrize("mode", ["adaptive", "adaptive_detach", "centered"])
@pytest.mark.parametrize("size", [1, 2, 64])
def test_degenerate(monkeypatch, mode, size):
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode=mode))
    s = torch.zeros(size, 100, requires_grad=True)
    v = kd.paper_skd_loss(s, s.detach(), .1)
    assert v.item() == 0
    assert torch.isfinite(torch.autograd.grad(v, s)[0]).all()


def test_adaptive_derivative(monkeypatch):
    s = torch.randn(64, 100, requires_grad=True)
    t = torch.randn_like(s)
    grads, vals = [], []
    for mode in ("adaptive", "adaptive_detach"):
        monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode=mode))
        v = kd.paper_skd_loss(s, t, .1)
        vals.append(v.item())
        grads.append(torch.autograd.grad(v, s)[0])
    assert vals[0] == vals[1]
    assert all(torch.isfinite(g).all() for g in grads)
    assert not torch.allclose(*grads)


def test_centered_bc_only(monkeypatch):
    s, t, y = torch.randn(64,100), torch.randn(64,100), torch.arange(64)
    base = kd.raw_loss_terms(s,t,y,False)
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode="centered"))
    result = kd.raw_loss_terms(s,t,y,False)
    for key in ("ce", "kd"):
        assert torch.equal(base[key],result[key])
    torch.testing.assert_close(kd.paper_skd_loss(s,t,.1),
                               kd.paper_skd_loss(s+torch.randn(64,1),t+torch.randn(64,1),.1))
