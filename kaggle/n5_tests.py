from dataclasses import replace
import pytest
import torch
import torch.nn.functional as F
import streamlined_kd_cifar100 as kd


def test_isotropic_dense(monkeypatch):
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode="isotropic", gram_div=0))
    s = torch.randn(8, 100, requires_grad=True)
    t = torch.randn_like(s)
    a, b = F.normalize(s), F.normalize(t)
    d = (a @ a.T - b @ b.T) / 100
    scalar = torch.cov(d.detach().T).diagonal().mean() + 5e-10
    factor = torch.linalg.cholesky(scalar * torch.eye(len(s)))
    dense = torch.linalg.solve_triangular(factor, d.T, upper=False).norm(dim=0).mean()
    actual = kd.paper_skd_loss(s, t, kd.CFG.tik)
    torch.testing.assert_close(actual, dense)
    torch.testing.assert_close(torch.autograd.grad(actual, s)[0], torch.autograd.grad(dense, s)[0])
    assert kd.paper_skd_loss(s, s, kd.CFG.tik).item() == 0


@pytest.mark.parametrize("mode", ["identity", "label_gram"])
def test_targets(monkeypatch, mode):
    s = torch.randn(8, 100, requires_grad=True)
    t = torch.randn_like(s)
    y = torch.arange(8) % 3
    base = kd.raw_loss_terms(s, t, y, track_stats=False)
    target = torch.eye(8) if mode == "identity" else F.one_hot(y, 100).float()
    mask = t.softmax(1).sum(0)
    expected = kd.paper_skd_loss(s, target, kd.CFG.tik) * (mask <= mask.median()).float().mean()
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode=mode))
    terms = kd.raw_loss_terms(s, t, y, track_stats=False)
    for key in ("ce", "kd"):
        torch.testing.assert_close(terms[key], base[key])
    torch.testing.assert_close(terms["bc"], expected)
    assert torch.isfinite(torch.autograd.grad(terms["bc"], s)[0]).all()
