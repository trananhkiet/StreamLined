import numpy as np
import torch
import pytest
from p0_probe import gram, metric
import streamlined_kd_cifar100 as skd


def test_split():
    labels = np.repeat(np.arange(100),500)
    train,val = skd.split_ids(labels)
    assert (train,val) == skd.split_ids(labels)
    assert not set(train) & set(val)
    assert len(train)==45000 and (np.bincount(labels[val])==50).all()


@pytest.mark.parametrize("b",[1,2,64])
def test_geometry(b):
    s = torch.randn(b,100,requires_grad=True)
    t = torch.randn_like(s)
    shift = torch.randn(b,1)
    torch.testing.assert_close(gram(s,True),gram(s*2+shift,True))
    torch.testing.assert_close(gram(s),gram(s*2))
    torch.testing.assert_close(s.softmax(1),(s+shift).softmax(1))
    for z in [torch.zeros_like(s),s*1e-10,s.half(),torch.ones_like(s)]:
        assert torch.isfinite(gram(z,True)).all()
    if b==1:
        return
    d = (gram(s)-gram(t))/100
    cov = torch.cov(d.T)
    base = skd.paper_skd_loss(s,t,.1)
    for v in [metric(d,cov,.1),metric(d*100,cov*10000,1000),
              skd.paper_skd_loss(s,t,.1,torch.ones_like(d))]:
        torch.testing.assert_close(v,base)
        torch.testing.assert_close(torch.autograd.grad(v,s,retain_graph=True)[0],
                                   torch.autograd.grad(base,s,retain_graph=True)[0])
    torch.testing.assert_close(metric(d,cov.detach(),.1),base)
    assert metric(d*0,cov,.1)<1e-7
