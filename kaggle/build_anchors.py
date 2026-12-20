"""Build the P4 bank from the training IDs only. Run with validation and mdistiller enabled."""
import json
import torch
from torch.nn import functional as F
import streamlined_kd_cifar100 as kd


@torch.no_grad()
def build():
    assert kd.CFG.validation and kd.CFG.teacher_source == "mdistiller"
    train, val = kd.make_loaders()
    ids = train.dataset.datasets[0].indices
    assert len(set(ids)) == 45000 and not set(ids).intersection(val.dataset.indices)
    teacher = kd.resnet56().requires_grad_(False).eval().to(kd.DEVICE)
    source = kd.obtain_teacher_checkpoint()
    teacher.load_state_dict(kd.load_state_dict(source))
    sums = torch.zeros(100, 100, dtype=torch.float64)
    counts = torch.zeros(100, dtype=torch.long)
    clean = torch.utils.data.Subset(val.dataset.dataset, ids)
    loader = torch.utils.data.DataLoader(clean, batch_size=128, num_workers=1, shuffle=False)
    for i, (x, y) in enumerate(loader):
        t = teacher(x.to(kd.DEVICE)).cpu()
        sums.index_add_(0, y, F.normalize(t-t.mean(1, keepdim=True)).double())
        counts += torch.bincount(y, minlength=100)
        if i % 25 == 0:
            print(i, len(loader), flush=True)
    assert counts.eq(450).all()
    bank = F.normalize(sums/counts[:,None]).float()
    artifact = dict(split=kd.sha256(kd.WORK_DIR/"split.json"), teacher=kd.sha256(source),
                    counts=counts.tolist(), anchors=bank.tolist())
    (kd.WORK_DIR/"anchors.json").write_text(json.dumps(artifact, separators=(",", ":")))


if __name__ == "__main__":
    build()
