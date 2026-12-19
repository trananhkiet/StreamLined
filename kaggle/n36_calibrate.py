"""Use the P0 training cache and E4 best weights with SEED=2022."""
from dataclasses import replace
from statistics import median
import torch
import streamlined_kd_cifar100 as kd

model = kd.resnet20().eval()
model.load_state_dict(torch.load("resnet20_skd_best.pth", map_location="cpu", weights_only=True))
norms = {mode: [] for mode in ("legacy", "pair_uniform", *kd.BALANCE_ALPHA)}
angles = []
for index in range(3, 100, 4):
    x, y, t, view, flags = torch.load(f"batches/{index}.pt", weights_only=True)
    assert view == "mixed"
    s = model(x)
    grads = {}
    for mode in norms:
        kd.CFG = replace(kd.CFG, bc_mode=mode)
        order = kd.pair_order(flags, 0, index) if mode == "pair_shuffle" else None
        loss = kd.raw_loss_terms(s, t, y, track_stats=False, bc_order=order)["bc"]
        g = torch.autograd.grad(loss, model.fc.weight, retain_graph=True)[0].flatten()
        grads[mode] = g
        norms[mode].append(g.norm().item())
    angles.append(torch.cosine_similarity(grads["balance25"], grads["pair_uniform"], dim=0).item())
print("median balance25/uniform cosine", median(angles))
for mode, series in norms.items():
    assert median(series) >= 1e-8
    print(mode, median(series), min(100, .5 * median(norms["legacy"]) / median(series)))
