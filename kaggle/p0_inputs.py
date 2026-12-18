"""Generate deterministic train-only diagnostic batches in a separate CPU process."""
from pathlib import Path
import torch
import streamlined_kd_cifar100 as skd


def generate():
    assert skd.CFG.validation and skd.CFG.seed == 2022 and skd.CFG.teacher_source == "mdistiller"
    train, val = skd.make_loaders()
    weak, strong = train.dataset.datasets
    clean = val.dataset.dataset
    teacher = skd.resnet56().requires_grad_(False).eval()
    state = skd.load_state_dict(skd.obtain_teacher_checkpoint())
    teacher.load_state_dict(state)
    skd.seed_everything(2022)
    ids = torch.randperm(len(weak), generator=torch.Generator().manual_seed(42))[:6400]
    Path("batches").mkdir(exist_ok=True)
    for i, positions in enumerate(ids.split(64)):
        view = ("clean", "weak", "strong", "mixed")[i % 4]
        flags = torch.arange(64) % 2 if view == "mixed" else torch.full((64,), int(view == "strong"))
        examples = [clean[weak.indices[j]] if view == "clean" else (weak, strong)[f][j]
                    for j, f in zip(positions.tolist(), flags.tolist())]
        x, y = torch.utils.data.default_collate(examples)
        with torch.no_grad():
            t = teacher(x)
        torch.save((x, y, t, view, flags), f"batches/{i}.pt")
        print(i, view, flush=True)


if __name__ == "__main__":
    generate()
