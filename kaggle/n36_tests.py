from dataclasses import replace
import pytest
import torch
import streamlined_kd_cifar100 as kd


@pytest.mark.parametrize("mode,alpha", [("balance25", .25), ("balance50", .5)])
@pytest.mark.parametrize("classes", [[0,0,1,2], [0,0,0,0], [0,1,2,3], [0]])
def test_balance(monkeypatch, mode, alpha, classes):
    s = torch.randn(len(classes),100,requires_grad=True)
    t = torch.randn_like(s,requires_grad=True)
    y = torch.tensor(classes)
    monkeypatch.setattr(kd, "CFG", replace(kd.CFG, bc_mode=mode))
    result = kd.pair_loss(s,t,y)
    errors = kd.pair_errors(s,t)
    intra, inter = [], []
    for i,label in enumerate(classes):
        for j in range(i):
            (intra if classes[j]==label else inter).append(errors[i,j])
    if intra and inter:
        expected = alpha*torch.stack(intra).mean()+(1-alpha)*torch.stack(inter).mean()
    elif intra or inter:
        expected = torch.stack(intra or inter).mean()
    else:
        expected = s.sum()*0
    torch.testing.assert_close(result,expected)
    result.backward()
    assert torch.isfinite(s.grad).all() and t.grad is None
    order = torch.arange(len(y)).flip(0)
    torch.testing.assert_close(result,kd.pair_loss(s[order],t[order],y[order]))
