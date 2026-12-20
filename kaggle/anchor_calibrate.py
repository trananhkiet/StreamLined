"""Run in P0 cache with train-only anchors.json."""
import json
from statistics import median
import torch
import streamlined_kd_cifar100 as kd

kd.seed_everything(2022)
model = kd.resnet20().train()
artifact = json.loads((kd.WORK_DIR / "anchors.json").read_text())
banks = {m: kd.anchor_bank(m, artifact) for m in ("prototype", "random", "class_corr")}
norms = {mode: [] for mode in ("task", *banks)}
for i in range(3, 100, 4):
    x,y,t,view,_ = torch.load(f"batches/{i}.pt",weights_only=True)
    assert view == "mixed"
    s = model(x)
    terms = kd.distillation_losses(s,t,y)
    values = {"task": terms["ce"]+terms["kd"]}
    values.update({m:kd.loss4(s,t,m,b) for m,b in banks.items()})
    for key,value in values.items():
        g = torch.autograd.grad(value, model.fc.weight, retain_graph=True)[0]
        norms[key].append(g.norm().item())
result = {}
for mode, series in norms.items():
    assert median(series) >= 1e-8
    result[mode] = dict(norm=median(series), weight=min(100, .05*median(norms["task"])/median(series)))
print(json.dumps(result))
