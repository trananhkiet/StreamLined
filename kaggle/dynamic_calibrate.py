"""Calibrate on the first 25 paired train batches without optimizer steps."""
from itertools import islice
import json
from statistics import median
import torch
import streamlined_kd_cifar100 as kd

assert kd.CFG.paired and kd.CFG.seed == 2022
loader, val = kd.make_loaders()
assert len(loader) == 1407 and len(loader.dataset) == 45000
assert not set(loader.dataset.weak.indices).intersection(val.dataset.indices)
teacher = kd.resnet56().requires_grad_(False).eval()
teacher.load_state_dict(kd.load_state_dict(kd.obtain_teacher_checkpoint()))
kd.seed_everything(2022)
student = kd.resnet20().train()
norms = {key: [] for key in ("task", *kd.DYNAMIC_MODES)}
for i, batch in enumerate(islice(loader,25)):
    x, y = kd.paired_batch(batch)
    with torch.no_grad():
        t = teacher(x)
    s = student(x)
    terms = kd.distillation_losses(s,t,y)
    values = {"task": terms["ce"]+terms["kd"]}
    for mode in kd.DYNAMIC_MODES:
        values[mode] = kd.dynamic_loss(s,t,mode,1,i)
    for mode,v in values.items():
        norms[mode].append(torch.autograd.grad(v,student.fc.weight,retain_graph=True)[0].norm().item())
assert all(median(v)>1e-8 for v in norms.values())
print(json.dumps({k:dict(norm=median(v),weight=min(100,.05*median(norms["task"])/median(v)))
                  for k,v in norms.items()}))
