from dataclasses import replace
import torch
import pytest
from torch.nn.functional import normalize
import streamlined_kd_cifar100 as kd


def test_shuffle():
    v = torch.arange(64)%2
    before = torch.get_rng_state()
    order = kd.pair_order(v, 1, 4)
    assert torch.equal(before, torch.get_rng_state())
    assert torch.equal(order, kd.pair_order(v,1,4))
    assert torch.equal(v[order],v)
    assert torch.equal(order.sort().values,torch.arange(64))
    assert not torch.equal(order,kd.pair_order(v,2,4))


@pytest.mark.parametrize("mode", kd.PAIR_MODES)
def test_pairs(monkeypatch, mode):
    s = torch.randn(8,100, requires_grad=True)
    t = torch.randn_like(s)
    y = torch.arange(8)
    base = kd.raw_loss_terms(s,t,y,False)
    monkeypatch.setattr(kd,"CFG",replace(kd.CFG,bc_mode=mode))
    order = kd.pair_order(y%2,1,1)
    terms = kd.raw_loss_terms(s,t,y,False,bc_order=order)
    for key in ("ce","kd"):
        assert torch.equal(terms[key],base[key])
    r = .1 + .9*t.softmax(1)[y,y]
    # All labels here are distinct, so balanced modes give full mass to inter-class pairs.
    # At B=8 every cross-class pair is also in the top eight.
    if mode in ("pair_uniform", "near8") or mode in kd.BALANCE_ALPHA:
        r = torch.ones_like(r)
    if mode == "pair_shuffle":
        r = r[order]
    a,b = normalize(s),normalize(t)
    i,j = torch.triu_indices(8,8,1)
    weights = r[i]*r[j]
    expected = ((((a@a.T-b@b.T)[i,j])**2)*weights).sum()/weights.sum()
    torch.testing.assert_close(terms["bc"],expected*.5)
    assert torch.isfinite(torch.autograd.grad(terms["bc"],s)[0]).all()
    assert kd.pair_loss(s[:1],t[:1],y[:1],y[:1]) == 0
