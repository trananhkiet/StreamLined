"""Run from P0 cache with kaggle/ on PYTHONPATH. Training data only."""
from dataclasses import replace
from statistics import median
import torch
import torch.nn.functional as F
import streamlined_kd_cifar100 as kd

model = kd.resnet20().eval()
model.load_state_dict(torch.load("resnet20_skd_best.pth", map_location="cpu", weights_only=True))
modes = ("legacy", "adaptive_detach", *kd.METRIC_MODES, "isotropic", "identity", "label_gram")
norms = {mode: [] for mode in modes}
cosines = []
for index in range(3, 100, 4):
    x, y, t, view, flags = torch.load(f"batches/{index}.pt", weights_only=True)
    assert view == "mixed"
    s = model(x)
    grads, values = {}, {}
    for mode in modes:
        kd.CFG = replace(kd.CFG, bc_mode=mode)
        loss = kd.raw_loss_terms(s, t, y, track_stats=False)["bc"]
        values[mode] = loss.item()
        g = torch.autograd.grad(loss, model.fc.weight, retain_graph=True)[0].flatten()
        grads[mode] = g
        norms[mode].append(g.norm().item())
    torch.testing.assert_close(grads["shrink05"] / 2**.5, grads["adaptive_detach"], atol=1e-6, rtol=1e-4)
    cosines.append(F.cosine_similarity(grads["shrink05"], grads["adaptive_detach"], dim=0).item())
print("median midpoint-detached cosine", median(cosines))
for mode, series in norms.items():
    assert median(series) >= 1e-8
    print(mode, median(series), min(100, .5 * median(norms["legacy"]) / median(series)))
