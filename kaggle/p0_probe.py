"""E4 best/last diagnostics. Run in the directory with original Kaggle outputs."""
import csv
import torch
from torch.nn import functional as F
import streamlined_kd_cifar100 as skd


def gram(z, center=False):
    if center:
        z = z - z.mean(1, keepdim=True)
    z = F.normalize(z.float(), dim=1)
    return z @ z.T


def metric(d, cov, ridge):
    inv = torch.linalg.solve(cov + ridge * torch.eye(len(d)), d.T).T
    return (inv * d).sum(1).clamp_min(1e-18).sqrt().mean()


def cosine(a, b):
    return F.cosine_similarity(a.flatten(), b.flatten(), dim=0).item()


def probe(model, index):
    x, y, t, view, flags = torch.load(f"batches/{index}.pt", weights_only=True)
    s = model(x)
    gen = torch.Generator().manual_seed(2022 + index)
    perm = torch.randperm(len(y), generator=gen)
    shift = torch.randn(len(y), 1, generator=gen)
    gs, gt = gram(s), gram(t)
    d = (gs - gt) / 100
    cov = torch.cov(d.T)
    eye = torch.eye(len(y))
    ridge = cov.trace().detach().div(len(y)).clamp_min(1e-9)
    raw = skd.raw_loss_terms(s, t, y, track_stats=False)
    weighted = skd.distillation_losses(s, t, y)
    task = weighted["ce"] + weighted["kd"]
    mask = (raw["bc"] / skd.paper_skd_loss(s, t, .1)).detach()
    losses = dict(**weighted, task=task, l2=d.norm(dim=1).mean()*mask,
                  detached=metric(d, cov.detach(), .1)*mask,
                  adaptive=metric(d, cov, ridge)*mask,
                  shrink=metric(d, .5*cov, 1.5*ridge)*mask,
                  teacher=metric(d, torch.cov(gt.T/100), ridge)*mask,
                  shuffled=skd.paper_skd_loss(s, t[perm], .1)*mask,
                  centered=skd.paper_skd_loss(s-s.mean(1,True), t-t.mean(1,True), .1)*mask)
    out = dict(batch=index, view=view, logit_mean=s.mean(1).abs().mean().item(),
               logit_norm=s.norm(dim=1).mean().item())
    for center, prefix in [(False, "raw"), (True, "center")]:
        g = gram(s, center)
        ev = torch.linalg.eigvalsh(torch.cov(((g-gram(t, center))/100).T)).clamp_min(0)
        p = ev / ev.sum()
        for k,v in dict(min=ev.min(), median=ev.median(), max=ev.max(), trace_b=ev.mean(),
                        rank=(-torch.special.xlogy(p,p).sum()).exp(), cond=(ev.max()+.1)/(ev.min()+.1),
                        max_ratio=ev.max()/.1, mean_ratio=ev.mean()/.1, min_weight=.1/(ev.max()+.1),
                        shift=(gram(s+shift,center)-g).abs().mean()).items():
            out[prefix+"_"+k] = v.item()
    params = (s, model.fc.weight, model.layer3[-1].conv2.weight)
    grads = {k:torch.autograd.grad(v, params, retain_graph=True) for k,v in losses.items()}
    for n, name in enumerate(("logits", "fc", "block")):
        for k,v in grads.items():
            out[name+"_norm_"+k] = v[n].norm().item()
            out[name+"_cos_bc_"+k] = cosine(v[n], grads["bc"][n])
            if k in raw:
                out[name+"_raw_"+k] = torch.autograd.grad(raw[k], params[n], retain_graph=True)[0].norm().item()
    valid = ~eye.bool()
    correct = t.argmax(1).eq(y).long()
    count = correct[:,None]+correct
    same = y[:,None].eq(y)
    def neighbors(g):
        return torch.zeros_like(valid).scatter_(1, g.masked_fill(~valid,-2).topk(8).indices, True)
    near = neighbors(gt)
    out["overlap"] = (near & neighbors(gs)).sum().item() / near.sum().item()
    conf = t.softmax(1).gather(1,y[:,None]).flatten()
    groups = dict(same=same, different=~same, near=near, far=~near,
                  both=count==2, one=count==1, neither=count==0,
                  high=conf[:,None]>=conf.median(), low=conf[:,None]<conf.median())
    if view == "mixed":
        pair = flags[:,None]+flags
        groups.update(ww=pair==0, ws=pair==1, ss=pair==2)
    rows = []
    for name, m in groups.items():
        m = m & valid
        row = dict(batch=index, view=view, group=name, count=m.sum().item())
        if m.any():
            a,b = gs[m],gt[m]
            grad = torch.autograd.grad((a-b).square().mean(),s,retain_graph=True)[0]
            row.update(teacher=b.mean().item(), std=b.std(unbiased=False).item(),
                       bias=(a-b).mean().item(), mae=(a-b).abs().mean().item(),
                       corr=cosine(a-a.mean(),b-b.mean()), norm=grad.norm().item(),
                       task_cos=cosine(grad,grads["task"][0]))
        rows.append(row)
    return out, rows


def run():
    assert skd.CFG.seed == 2022 and skd.CFG.sample_weight_mode == "none"
    model = skd.resnet20().eval()
    for tag, path in [("best","resnet20_skd_best.pth"), ("last","last_checkpoint.pt")]:
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state if tag=="best" else state["student"])
        with open(tag+"_diagnostics.csv","w") as f, open(tag+"_groups.csv","w") as g:
            for i in range(100):
                out, rows = probe(model,i)
                if i == 0:
                    writer = csv.DictWriter(f,fieldnames=list(out))
                    groups = csv.DictWriter(g,fieldnames=list(max(rows,key=len)))
                    writer.writeheader()
                    groups.writeheader()
                writer.writerow(out)
                groups.writerows(rows)
                print(tag,i,flush=True)


if __name__ == "__main__":
    run()
