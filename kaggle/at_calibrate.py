"""Calibrate on the first 25 standard train batches without optimizer steps."""
from itertools import islice
import json
from statistics import median
import torch
import streamlined_kd_cifar100 as kd

assert not kd.CFG.paired and kd.CFG.seed == 2022
loader, val = kd.make_loaders()
assert len(loader) == 1407 and len(loader.dataset) == 90000
assert all(not set(ds.indices).intersection(val.dataset.indices) for ds in loader.dataset.datasets)
teacher = kd.resnet56().requires_grad_(False).eval()
teacher.load_state_dict(kd.load_state_dict(kd.obtain_teacher_checkpoint()))
kd.seed_everything(2022)
student = kd.resnet20().train()
norms = {key: [] for key in ("task", "at")}
for i, batch in enumerate(islice(loader,25)):
    x, y = batch
    with torch.no_grad():
        t,tm = teacher(x,True)
    s,sm = student(x,True)
    terms = kd.distillation_losses(s,t,y)
    values = {"task": terms["ce"]+terms["kd"]}
    values["at"] = kd.attention_transfer(sm,tm)
    for mode,v in values.items():
        norms[mode].append(torch.autograd.grad(v,student.layer3[-1].conv2.weight,retain_graph=True)[0].norm().item())
assert all(median(v)>1e-8 for v in norms.values())
print(json.dumps({k:dict(norm=median(v),weight=min(100,.05*median(norms["task"])/median(v)))
                  for k,v in norms.items()}))
