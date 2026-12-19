"""Run with ALLOW_CPU=1 python -m pytest n2_tests.py p0_tests.py."""
from dataclasses import replace

import pytest
import torch
import torch.nn.functional as F

import streamlined_kd_cifar100 as kd


def test_replay_and_pair_count():
    state = torch.get_rng_state()
    p = kd.relation_permutation(64, 1, 7)
    assert torch.equal(torch.get_rng_state(), state)
    assert torch.equal(p, kd.relation_permutation(64, 1, 7))
    assert not torch.equal(p, kd.relation_permutation(64, 1, 8))
    assert torch.equal(p.sort().values, torch.arange(64))
    assert kd.changed_relations(torch.tensor([1, 0, 2, 3])) == pytest.approx(4 / 6)


def test_permutation_only_changes_bc(monkeypatch):
    s = torch.randn(64, 100, requires_grad=True)
    t = torch.randn_like(s)
    y = torch.arange(64)
    p = kd.relation_permutation(64, 3, 2)
    base = kd.raw_loss_terms(s, t, y, False)
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode="permuted"))
    perm = kd.raw_loss_terms(s, t, y, False, bc_order=p)
    for key in ("ce", "kd"):
        assert torch.equal(base[key], perm[key])
    torch.testing.assert_close(perm["bc"], kd.paper_skd_loss(s, t[p], .1) * .5)
    assert torch.isfinite(torch.autograd.grad(perm["bc"], s)[0]).all()
    with pytest.raises(ValueError):
        kd.raw_loss_terms(s, t, y, False)


@pytest.mark.parametrize("b", [2, 16, 64])
def test_row_l2(monkeypatch, b):
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode="row_l2"))
    s = torch.randn(b, 100, requires_grad=True)
    t = torch.randn_like(s)
    a, z = F.normalize(s), F.normalize(t)
    expected = (a @ a.T - z @ z.T).norm(dim=1).mean() / 100
    actual = kd.paper_skd_loss(s, t, .1)
    torch.testing.assert_close(actual, expected)
    zero = kd.paper_skd_loss(s, s.detach(), .1)
    assert zero == 0 and torch.isfinite(torch.autograd.grad(zero, s)[0]).all()
