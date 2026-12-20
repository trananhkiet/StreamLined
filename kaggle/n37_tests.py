from dataclasses import replace
import pytest
import torch
import streamlined_kd_cifar100 as kd


@pytest.mark.parametrize("n,classes", [(1,1),(8,8),(64,1),(64,12)])
def test_neighbor_partition(monkeypatch, n, classes):
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG,bc_mode="near8"))
    y = torch.arange(n) % classes
    s = torch.randn(n,100,requires_grad=True)
    t = torch.randn_like(s,requires_grad=True)
    same, near, far = kd.neighbor_masks(t,y)
    assert torch.equal(same.int()+near.int()+far.int(),torch.triu(torch.ones(n,n),1))
    assert torch.equal(same,torch.triu(y[:,None]==y,1))
    z = torch.nn.functional.normalize(t.detach())
    similarity = z @ z.T
    ref = torch.zeros_like(near)
    for i in range(n):
        ids = [j for j in range(n) if y[i]!=y[j]]
        for j in sorted(ids,key=lambda j:float(similarity[i,j]),reverse=True)[:8]:
            ref[min(i,j),max(i,j)] = True
    assert torch.equal(near,ref)
    result = kd.pair_loss(s,t,y)
    err = kd.pair_errors(s,t)
    inter = [err[g].mean() for g in (near,far) if g.any()]
    value = err[same].sum()
    if inter:
        value = value + (near|far).sum()*torch.stack(inter).mean()
    torch.testing.assert_close(result,value/max(1,n*(n-1)//2))
    result.backward()
    assert torch.isfinite(s.grad).all() and t.grad is None
