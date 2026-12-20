import pytest
import torch
import streamlined_kd_cifar100 as kd


@pytest.mark.parametrize("mode", ["prototype","random","class_corr"])
@pytest.mark.parametrize("n", [1,2,64])
def test_geometry(mode,n):
    s = torch.randn(n,100,requires_grad=True)
    t = torch.randn_like(s,requires_grad=True)
    bank = kd.anchor_bank("random").requires_grad_()
    result = kd.loss4(s,t,mode,bank)
    assert kd.loss4(s,s,mode,bank) == 0
    assert kd.loss4(s*0,t*0,mode,bank) == 0
    if mode != "class_corr":
        torch.testing.assert_close(result,kd.loss4(s+1,t-2,mode,bank))
        a,b = kd.centered_units(s),kd.centered_units(t)
        torch.testing.assert_close(result,((a@bank.T)-(b@bank.T)).square().mean())
    elif n == 64:
        mask = ~torch.eye(100,dtype=torch.bool)
        expected = (torch.corrcoef(s.T)-torch.corrcoef(t.T)).square()[mask].mean()
        torch.testing.assert_close(result,expected)
    result.backward()
    assert torch.isfinite(s.grad).all() and t.grad is None and bank.grad is None


def test_fixed_random():
    state = torch.get_rng_state()
    bank = kd.anchor_bank("random")
    assert torch.equal(state,torch.get_rng_state())
    assert torch.equal(bank,kd.anchor_bank("random"))
    torch.testing.assert_close(bank.mean(1),torch.zeros(100))
    torch.testing.assert_close(bank.norm(dim=1),torch.ones(100))


def test_reject_wrong_split(monkeypatch):
    monkeypatch.setattr(kd,"sha256",lambda path: "expected")
    with pytest.raises(ValueError,match="split"):
        kd.anchor_bank("prototype",dict(split="other"))
