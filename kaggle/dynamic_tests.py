import torch
import pytest
import streamlined_kd_cifar100 as kd


def test_view_alignment():
    y = torch.arange(32)
    ids = y*7
    x, labels = kd.paired_batch((ids,ids+1,y,ids))
    assert torch.equal(x[:32]+1,x[32:])
    assert torch.equal(labels[:32],labels[32:])
    with pytest.raises(ValueError):
        kd.paired_batch((ids,ids+1,y,y*0))


@pytest.mark.parametrize("n",[1,8,32])
def test_dynamics(n):
    s = torch.randn(2*n,100,requires_grad=True)
    t = torch.randn_like(s,requires_grad=True)
    assert kd.dynamic_loss(s,s,"dynamic",1,0)==0
    same = s[:n].repeat(2,1)
    assert torch.allclose(kd.gram_delta(same),torch.zeros(n,n))
    value = kd.dynamic_loss(s,t,"dynamic",1,0)
    if n>1:
        idx = torch.triu_indices(n,n,offset=1)
        ref = (kd.gram_delta(s)-kd.gram_delta(t))[idx[0],idx[1]].square().mean()
        torch.testing.assert_close(value,ref)
        rng = torch.get_rng_state()
        p = kd.relation_permutation(n,1,0)
        shuffled = kd.dynamic_loss(s,t,"dynamic_perm",1,0)
        assert torch.equal(rng,torch.get_rng_state())
        torch.testing.assert_close(shuffled,kd.dynamic_loss(s,torch.cat([t[:n][p],t[n:][p]]),"dynamic",1,0))
    value.backward()
    assert torch.isfinite(s.grad).all() and t.grad is None


def test_odd_views():
    with pytest.raises(ValueError):
        kd.gram_delta(torch.zeros(3,100))
