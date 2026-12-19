from dataclasses import replace
import pytest
import torch
import torch.nn.functional as F
import streamlined_kd_cifar100 as kd


@pytest.mark.parametrize("mode", kd.METRIC_MODES)
@pytest.mark.parametrize("n", [1, 2, 64])
def test_metric(monkeypatch, mode, n):
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode=mode))
    s = torch.randn(n, 100, requires_grad=True)
    t = torch.randn_like(s)
    v = kd.paper_skd_loss(s, t, .1)
    assert torch.isfinite(v) and torch.isfinite(torch.autograd.grad(v, s)[0]).all()
    z = kd.paper_skd_loss(s, s.detach(), .1)
    assert z == 0 and torch.isfinite(torch.autograd.grad(z, s)[0]).all()
    if n == 1:
        return
    a, b = F.normalize(s), F.normalize(t)
    target = b @ b.T / 100
    d = (a @ a.T - b @ b.T) / 100
    mat, _ = kd.detached_metric(d, target, mode)
    assert not mat.requires_grad
    cov = torch.cov((target if mode == "teacher_cov" else d).T)
    rho = kd.SHRINKAGE.get(mode)
    ref = (cov + (cov.trace()/n + 1e-9)*torch.eye(n) if rho is None else
           (1-rho)*cov + (rho*cov.trace()/n + 5e-10)*torch.eye(n))
    torch.testing.assert_close(mat, ref, atol=1e-10, rtol=1e-4)


def test_midpoint(monkeypatch):
    s = torch.randn(64, 100, requires_grad=True)
    t = torch.randn_like(s)
    def run(mode, scale):
        monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode=mode))
        loss = kd.paper_skd_loss(s,t,.1) * scale
        return loss, torch.autograd.grad(loss, s)[0]
    torch.testing.assert_close(run("adaptive_detach",1.), run("shrink05",2**-.5))
