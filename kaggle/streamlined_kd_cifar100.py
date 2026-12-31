# %% [markdown]
# # Streamlined KD: ResNet56 -> ResNet20 on CIFAR-100
#
# This notebook-ready script reproduces the homogeneous-architecture experiment
# reported in the repository README. It intentionally keeps the paper code's
# two-view training set and SKD loss semantics, while fixing execution issues
# such as path handling, global-best checkpointing, and deterministic seeding.

# %%
from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import random
import shutil
import tarfile
import time
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageEnhance, ImageOps
from torch.utils.data import ConcatDataset, DataLoader
from tqdm.auto import tqdm


@dataclass(frozen=True)
class Config:
    validation: bool = os.getenv("VALIDATION", "0") == "1"
    seed: int = int(os.getenv("SEED", "2021"))
    epochs: int = int(os.getenv("EPOCHS", "240"))
    # "skd": released repo teacher (71.59%, runs B..E3); "mdistiller": standard CRD teacher (72.34%, run E4).
    teacher_source: str = os.getenv("TEACHER_SOURCE", "skd")
    # Teacher/student pair (CIFAR ResNets of the paper table). Defaults keep the ResNet56 -> ResNet20 reproduction unchanged.
    teacher_arch: str = os.getenv("TEACHER_ARCH", "resnet56")
    student_arch: str = os.getenv("STUDENT_ARCH", "resnet20")
    batch_size: int = int(os.getenv("BATCH_SIZE", "64"))
    num_workers: int = int(os.getenv("NUM_WORKERS", "2"))
    learning_rate: float = float(os.getenv("LEARNING_RATE", "0.1"))
    momentum: float = 0.9
    weight_decay: float = 5e-4
    lr_milestones: tuple[int, ...] = tuple(int(m) for m in os.getenv("LR_MILESTONES", "150,180,210").split(","))
    temperature: float = float(os.getenv("TEMPERATURE", "4.0"))
    tik: float = 1e-1
    ce_weight: float = float(os.getenv("CE_WEIGHT", "0.5"))
    kd_weight: float = float(os.getenv("KD_WEIGHT", "0.5"))
    # "scalar": repo/run-B behavior, mean(KL) * mask  (mask has no real selection effect)
    # "per_sample": experiment A1, mean(mask_i * KL_i)
    kd_route: str = os.getenv("KD_ROUTE", "none")
    kd_mask_mode: str = os.getenv("KD_MASK_MODE", "scalar")
    # Which samples the confidence mask keeps: "low" (repo/A1: teacher confidence <= median) or
    # "high" (experiment A2: teacher confidence >= median). Only changes the KD mask, not the BC mask.
    kd_mask_select: str = os.getenv("KD_MASK_SELECT", "low")
    # Weight of the SKD/BC (Gram-matrix) term. Negative (default) = share kd_weight, i.e. runs A/B/A1/A2 behavior.
    # Experiment A3 sweeps this independently of kd_weight (0 / 0.5 / 2.0).
    lambda_bc: float = float(os.getenv("LAMBDA_BC", "-1"))
    # Plan item "B" (Logit Standardization, CVPR 2024): z_hat = (z - mean(z)) / (std(z) + 1e-7) per sample, applied to
    # BOTH student and teacher logits inside the KL branch only (CE, Gram/BC and the confidence masks keep raw logits).
    logit_std: bool = os.getenv("LOGIT_STD", "0") == "1"
    # Plan item "C" (DKD, Zhao et al. CVPR 2022): replaces the KL + BC terms by
    #   L = dkd_ce_weight * CE + min(epoch / dkd_warmup, 1) * (dkd_alpha * TCKD + dkd_beta * NCKD)
    # following megvii-research/mdistiller (configs/cifar100/dkd/res56_res20.yaml: CE 1.0, alpha 1, beta 2, T 4, warmup 20).
    # "skd" (default) keeps every previous experiment unchanged.
    loss_mode: str = os.getenv("LOSS_MODE", "skd")
    dkd_alpha: float = float(os.getenv("DKD_ALPHA", "1.0"))
    dkd_beta: float = float(os.getenv("DKD_BETA", "2.0"))
    dkd_warmup: int = int(os.getenv("DKD_WARMUP", "20"))
    dkd_ce_weight: float = float(os.getenv("DKD_CE_WEIGHT", "1.0"))
    # Plan item "D" (DOT, Wang et al. ICCV 2023): "dot" keeps SEPARATE momentum buffers for the task loss (CE) and the
    # distillation loss (KD + BC), with momentum 0.9 -/+ dot_delta, following megvii-research/mdistiller (DELTA 0.075).
    # "sgd" (default) is the plain optimizer used by every previous experiment.
    optim_mode: str = os.getenv("OPTIM_MODE", "sgd")
    dot_delta: float = float(os.getenv("DOT_DELTA", "0.075"))
    # Every N batches log the L2 norm of d(loss term)/d(last-layer weight) for CE/KD/BC (0 disables).
    grad_log_every: int = int(os.getenv("GRAD_LOG_EVERY", "100"))
    # Plan item "F" (user idea, 2026-11-05): per-sample CE/KD weight by teacher correctness on the training sample.
    #   w_i = sw_trust if teacher argmax == label else sw_distrust;  L = mean((1 - w_i) CE_i) + mask * mean(w_i KL_i) + bc
    # "none" (default) keeps every previous experiment unchanged; with sw_trust = sw_distrust = 0.5 it equals run B/E4.
    # "teacher_prob" (soft, CCKD-style): w_i = sw_distrust + (sw_trust - sw_distrust) * p_teacher(label_i), softmax at T=1.
    sample_weight_mode: str = os.getenv("SAMPLE_WEIGHT_MODE", "none")
    # Plan item "D2" (error-aware decoupled KD, user direction 2026-11-12): only with SAMPLE_WEIGHT_MODE=teacher_correct.
    # "full" (default) keeps the full KL on every sample (= F1). "nckd_only": on samples where the teacher is WRONG, drop the target-class
    # part (TCKD) of the KL and keep only the non-target part: KL = TCKD + (1 - p_T[y]) * NCKD  =>  KD_i = (1 - p_T[y]) * NCKD_i  (T^2 scaled).
    # On samples where the teacher is right the full KL is kept. CE/KD sample weights (0.6/0.4) are unchanged.
    wrong_kd_mode: str = os.getenv("WRONG_KD_MODE", "full")
    # Plan item "J2" (shuffled-reliability control): "teacher_correct_shuffled" computes the F1 weights (sw_trust/sw_distrust by teacher
    # correctness) and then randomly permutes them WITHIN the batch (weights only; labels/logits untouched; the same permuted weight is used
    # for CE and KD), so the number of trust/distrust weights is unchanged but they are decoupled from the sample's teacher correctness.
    # Plan item "J1" (constant-weight control) needs no new mode: SAMPLE_WEIGHT_MODE=teacher_correct with SW_TRUST = SW_DISTRUST = 0.5384.
    sw_trust: float = float(os.getenv("SW_TRUST", "0.6"))
    sw_distrust: float = float(os.getenv("SW_DISTRUST", "0.4"))
    # Plan items "L1"/"L2" (2026-11-27): where does the extra KD weight (w_i - sw_distrust) of trusted samples go?
    #   "full" (default, = F1b): KD_i = w_i * KL_i.
    #   "tckd": KD_i = sw_distrust * KL_i + (w_i - sw_distrust) * TCKD_i   (boost only the target-vs-rest binary part)
    #   "nckd": KD_i = sw_distrust * KL_i + (w_i - sw_distrust) * NCKD_w_i (boost only the non-target "dark knowledge" part)
    # with KL = TCKD + (1 - p_T[y]) * NCKD (DKD identity; NCKD_w = (1 - p_T[y]) * NCKD, all T^2 scaled). CE weight stays 1 - w_i.
    correct_boost_part: str = os.getenv("CORRECT_BOOST_PART", "full")
    # Plan item "L3": a sample is trusted (weight sw_trust) when the label is in the teacher's top-k (1 = argmax, the F1b default).
    trust_topk: int = int(os.getenv("TRUST_TOPK", "1"))
    # Plan item "L4": CE weight per sample. "complement" (default, = F1b): 1 - w_i.  "fixed": CE_WEIGHT (0.5) on every sample,
    # so only the KD weight depends on teacher correctness (CE and KD no longer sum to 1 on trusted samples).
    ce_weight_mode: str = os.getenv("CE_WEIGHT_MODE", "complement")
    # Plan item "G1": "swap" fixes the teacher's soft label on training samples it misclassifies by swapping the logit of its
    # predicted (wrong) class with the logit of the true class; applied to the teacher logits used by KD, BC and the masks.
    # Evaluation of the teacher on the test set is untouched. "none" (default) keeps every previous experiment unchanged.
    teacher_correction: str = os.getenv("TEACHER_CORRECTION", "none")
    # Plan item "F4": from epoch `late_kd_start` (1-indexed, 0 = off) the KD weight w_i and the BC weight are multiplied by
    # `late_kd_scale`, so CE gets 1 - scale * w_i. Only defined on top of SAMPLE_WEIGHT_MODE=teacher_correct / teacher_prob.
    late_kd_start: int = int(os.getenv("LATE_KD_START", "0"))
    late_kd_scale: float = float(os.getenv("LATE_KD_SCALE", "0.5"))

    # Plan item "H" (RW-DIR, user idea 2026-11-09): reliability-weighted Gram difference inside the BC term.
    #   r_i = 1 if argmax(teacher) == label else gram_r_wrong;  W_ij = sqrt(r_i r_j) / mean_kl sqrt(r_k r_l);  D' = W * (G_S - G_T)
    # D' then goes through the unchanged SKD Tikhonov + Cholesky + Mahalanobis. "none" (default) keeps every earlier run unchanged;
    # gram_r_wrong = 1.0 gives W = 1 and is bit-exact with the baseline.
    gram_weight_mode: str = os.getenv("GRAM_WEIGHT_MODE", "none")
    # Plan item "I1": divisor of the Gram difference inside the BC term. 0 (default) = num_classes, i.e. the authors' code
    # (G_S - G_T) / C, which makes Cov(D) << the Tikhonov term (0.1) so the Mahalanobis distance degenerates to ||d|| / sqrt(0.1).
    # Set GRAM_DIV=1 to drop the 1/C scaling (Cov(D) then comparable to the Tikhonov term); retune LAMBDA_BC with it.
    paired: bool = os.getenv("PAIRED", "0") == "1"
    loss4_mode: str = os.getenv("LOSS4_MODE", "none")
    loss4_weight: float = float(os.getenv("LOSS4_WEIGHT", "0"))
    bc_mode: str = os.getenv("BC_MODE", "legacy")
    gram_div: float = float(os.getenv("GRAM_DIV", "0"))
    gram_r_wrong: float = float(os.getenv("GRAM_R_WRONG", "0.5"))
    # Cross-view KD (CV1): for STRONG-view samples the KD target is teacher(independent weak view of the SAME original
    # image) instead of teacher(strong view). Student inputs, CE, BC, the scalar KD mask and batch order are unchanged.
    cross_view_kd: bool = os.getenv("CROSS_VIEW_KD", "0") == "1"
    # VW1 (SAMPLE_WEIGHT_MODE=view_fixed): deterministic per-VIEW KD weight (CE gets 1 - w), no per-sample teacher information.
    # Defaults = F1b's measured per-view means (weak 0.598, strong 0.540).
    sw_view_weak: float = float(os.getenv("SW_VIEW_WEAK", "0.598"))
    sw_view_strong: float = float(os.getenv("SW_VIEW_STRONG", "0.540"))

    @property
    def bc_weight(self) -> float:
        return self.kd_weight if self.lambda_bc < 0 else self.lambda_bc
    # Set to a positive integer only for a quick pipeline smoke test.
    limit_train_batches: int = int(os.getenv("LIMIT_TRAIN_BATCHES", "0"))
    limit_eval_batches: int = int(os.getenv("LIMIT_EVAL_BATCHES", "0"))


CFG = Config()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
WORK_DIR = Path("/kaggle/working/streamlined_kd") if Path("/kaggle/working").exists() else Path.cwd() / "kaggle_outputs"
DATA_DIR = Path("/kaggle/working/data") if Path("/kaggle/working").exists() else Path.cwd() / "data"
KAGGLE_CIFAR_DIR = Path(os.getenv("CIFAR_DIR", "/kaggle/input/cifar100"))
WORK_DIR.mkdir(parents=True, exist_ok=True)
DATA_DIR.mkdir(parents=True, exist_ok=True)

print(f"PyTorch: {torch.__version__}")
print(f"torchvision: {torchvision.__version__}")
print(f"device: {DEVICE}")
if DEVICE.type != "cuda" and os.getenv("ALLOW_CPU", "0") != "1":
    raise RuntimeError("This 240-epoch experiment requires a Kaggle GPU. Enable GPU in Notebook settings.")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = (CFG.seed + worker_id) % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


seed_everything(CFG.seed)

# %% [markdown]
# ## Minimal CIFAR ResNet implementation
#
# Only the ResNet20 student and ResNet56 teacher are retained from the original
# repository. Both return logits directly because SKD does not consume features.

# %%
def conv3x3(in_planes: int, out_planes: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_planes, out_planes, 3, stride=stride, padding=1, bias=False)


class BasicBlock(nn.Module):
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x if self.downsample is None else self.downsample(x)
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual, inplace=True)


class CifarResNet(nn.Module):
    def __init__(self, depth: int, num_classes: int = 100):
        super().__init__()
        if (depth - 2) % 6 != 0:
            raise ValueError("CIFAR ResNet depth must be 6n+2")
        blocks_per_stage = (depth - 2) // 6
        self.inplanes = 16
        self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, blocks_per_stage, stride=1)
        self.layer2 = self._make_layer(32, blocks_per_stage, stride=2)
        self.layer3 = self._make_layer(64, blocks_per_stage, stride=2)
        self.fc = nn.Linear(64, num_classes)

        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def _make_layer(self, planes: int, blocks: int, stride: int) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers.extend(BasicBlock(planes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor, return_stages=False, return_features=False):
        x = F.relu(self.bn1(self.conv1(x)), inplace=True)
        first = self.layer1(x)
        second = self.layer2(first)
        third = self.layer3(second)
        features = torch.flatten(F.avg_pool2d(third, 8), 1)
        logits = self.fc(features)
        if return_features:
            return logits, features
        return (logits, (first, second, third)) if return_stages else logits


def attention_transfer(student_maps, teacher_maps):
    """Distiller/AT.py at_loss, p=2, restricted to aligned CIFAR stages."""
    def energy(z):
        return F.normalize(z.square().mean(1).flatten(1))
    if len(student_maps) != 3 or len(teacher_maps) != 3:
        raise ValueError("Expected three stages")
    total = 0.
    for s, t, size in zip(student_maps, teacher_maps, (32, 16, 8)):
        if s.shape[0] != t.shape[0] or s.shape[2:] != (size, size) or t.shape[2:] != (size, size):
            raise ValueError("Misaligned CIFAR stages")
        total = total + F.mse_loss(energy(s), energy(t.detach()))
    return total


def resnet20() -> CifarResNet:
    return CifarResNet(20, num_classes=100)


def resnet32() -> CifarResNet:
    return CifarResNet(32, num_classes=100)


def resnet110() -> CifarResNet:
    return CifarResNet(110, num_classes=100)


def resnet56() -> CifarResNet:
    return CifarResNet(56, num_classes=100)

# %% [markdown]
# ## Paper data pipeline
#
# The repository concatenates two complete CIFAR-100 training sets: one weakly
# augmented and one strongly augmented with its custom RandAugment. This means
# each epoch contains 100,000 samples, not 50,000.

# %%
def _autocontrast(img: Image.Image, _: float) -> Image.Image:
    return ImageOps.autocontrast(img)


def _brightness(img: Image.Image, value: float) -> Image.Image:
    return ImageEnhance.Brightness(img).enhance(value)


def _color(img: Image.Image, value: float) -> Image.Image:
    return ImageEnhance.Color(img).enhance(value)


def _contrast(img: Image.Image, value: float) -> Image.Image:
    return ImageEnhance.Contrast(img).enhance(value)


def _equalize(img: Image.Image, _: float) -> Image.Image:
    return ImageOps.equalize(img)


def _identity(img: Image.Image, _: float) -> Image.Image:
    return img


def _posterize(img: Image.Image, value: float) -> Image.Image:
    return ImageOps.posterize(img, max(1, int(value)))


def _rotate(img: Image.Image, value: float) -> Image.Image:
    return img.rotate(value)


def _sharpness(img: Image.Image, value: float) -> Image.Image:
    return ImageEnhance.Sharpness(img).enhance(value)


def _shear_x(img: Image.Image, value: float) -> Image.Image:
    return img.transform(img.size, Image.Transform.AFFINE, (1, value, 0, 0, 1, 0))


def _shear_y(img: Image.Image, value: float) -> Image.Image:
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0, value, 1, 0))


def _solarize(img: Image.Image, value: float) -> Image.Image:
    return ImageOps.solarize(img, value)


def _translate_x(img: Image.Image, value: float) -> Image.Image:
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, value * img.size[0], 0, 1, 0))


def _translate_y(img: Image.Image, value: float) -> Image.Image:
    return img.transform(img.size, Image.Transform.AFFINE, (1, 0, 0, 0, 1, value * img.size[1]))


def _cutout(img: Image.Image, value: float) -> Image.Image:
    size = value * img.size[0]
    x0 = int(max(0, np.random.uniform(img.size[0]) - size / 2))
    y0 = int(max(0, np.random.uniform(img.size[1]) - size / 2))
    result = img.copy()
    ImageDraw.Draw(result).rectangle((x0, y0, min(img.size[0], x0 + size), min(img.size[1], y0 + size)), fill=(125, 123, 114))
    return result


class PaperRandAugment:
    def __init__(self, n: int = 2):
        self.n = n
        self.operations = [
            (_autocontrast, 0, 1), (_brightness, 0.05, 0.95), (_color, 0.05, 0.95),
            (_contrast, 0.05, 0.95), (_equalize, 0, 1), (_identity, 0, 1),
            (_posterize, 0, 1), (_rotate, -30, 30), (_sharpness, 0.05, 0.95),
            (_shear_x, -0.3, 0.3), (_shear_y, -0.3, 0.3), (_solarize, 0, 256),
            (_translate_x, -0.3, 0.3), (_translate_y, -0.3, 0.3),
        ]

    def __call__(self, img: Image.Image) -> Image.Image:
        for operation, low, high in random.choices(self.operations, k=self.n):
            img = operation(img, low + (high - low) * random.random())
        return _cutout(img, random.random() * 0.5)


def prepare_cifar100() -> None:
    """Stage Kaggle's original CIFAR-100 Python files for torchvision.

    CIFAR100 still verifies the official MD5 checksums after these links are made.
    """
    candidates = [KAGGLE_CIFAR_DIR]
    input_root = Path("/kaggle/input")
    if input_root.is_dir():
        candidates.extend(path.parent for path in input_root.rglob("train"))
    source_dir = next(
        (path for path in candidates if all((path / name).is_file() for name in ("train", "test", "meta"))),
        None,
    )
    if source_dir is None:
        raise RuntimeError(
            "Attached CIFAR-100 files train/test/meta were not found under /kaggle/input. "
            "Refusing to use the slow external download."
        )

    target_dir = DATA_DIR / torchvision.datasets.CIFAR100.base_folder
    target_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train", "test", "meta"):
        source = source_dir / name
        target = target_dir / name
        if not source.is_file():
            raise FileNotFoundError(f"Required Kaggle CIFAR-100 file is missing: {source}")
        if not target.exists():
            target.symlink_to(source)
    print(f"Using checksum-verified CIFAR-100 from {source_dir}")


class CrossViewCIFAR(torch.utils.data.Dataset):
    """Wraps the untransformed CIFAR-100 train set. Returns (x_student, y, x_teacher_kd, index, is_strong).

    weak set  : x_student = weak(img),   x_teacher_kd = x_student            (same tensor, KD target as in E4)
    strong set: x_student = strong(img), x_teacher_kd = weak(img) (a fresh, independent weak view of the SAME image)
    """

    def __init__(self, base, student_transform, teacher_transform=None, is_strong: int = 0):
        self.base, self.student_transform, self.teacher_transform, self.is_strong = base, student_transform, teacher_transform, is_strong

    def __len__(self) -> int:
        return len(self.base.data)

    def __getitem__(self, index: int):
        img, target = Image.fromarray(self.base.data[index]), int(self.base.targets[index])   # as torchvision.CIFAR100
        x = self.student_transform(img)
        x_teacher = x if self.teacher_transform is None else self.teacher_transform(img)
        return x, target, x_teacher, index, self.is_strong


class ViewTagged(torch.utils.data.Dataset):
    """VS1: returns (*dataset[i], view_id). The wrapped dataset is called exactly as before (same transforms, same RNG draws);
    view_id = 0 for the weak set and 1 for the strong set of the ConcatDataset."""

    def __init__(self, dataset, view_id: int):
        self.dataset, self.view_id = dataset, view_id

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, target = self.dataset[index]
        return image, target, self.view_id


def split_ids(labels, per_class=50):
    labels = np.asarray(labels)
    rng = np.random.default_rng(42)
    val = []
    for label in np.unique(labels):
        ids = np.flatnonzero(labels == label)
        if not 0 < per_class < len(ids):
            raise ValueError("Invalid holdout size")
        val.extend(rng.permutation(ids)[:per_class].tolist())
    return np.setdiff1d(np.arange(len(labels)), val).tolist(), sorted(val)


class PairedViews(torch.utils.data.Dataset):
    def __init__(self, weak, strong):
        if weak.indices != strong.indices:
            raise ValueError("Mismatched image IDs")
        self.weak, self.strong = weak, strong

    def __len__(self):
        return len(self.weak)

    def __getitem__(self, i):
        w, y = self.weak[i]
        s, other = self.strong[i]
        if y != other:
            raise ValueError("Mismatched labels")
        return w, s, y, self.weak.indices[i]


def paired_batch(batch):
    w, s, y, ids = batch
    if ids.unique().numel() != len(ids):
        raise ValueError("Duplicate ID in paired batch")
    return torch.cat((w, s)), y.repeat(2)


class IndexedTrainingSet(torch.utils.data.Dataset):
    """Keep a stable key per image and augmentation stream across shuffles."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.gap = torch.zeros(len(dataset))
        self.paused = torch.zeros(len(dataset), dtype=torch.bool)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x, y, index

    @torch.no_grad()
    def update(self, ids, gap, instant=False):
        gap = gap.detach().cpu()
        old = self.paused[ids]
        score = gap if instant else .9 * self.gap[ids] + .1 * gap
        paused = score > .05
        if not instant:
            paused |= old & (score > 0)
        self.gap[ids], self.paused[ids] = score, paused
        return paused, old & ~paused


def kd_gates(student, losses, mode):
    if mode == "cnn":
        return 1., 0.
    if mode == "fc":
        return 0., 1.
    params = dict(student.named_parameters())
    grads = [torch.autograd.grad(losses[k], tuple(params.values()), retain_graph=True)
             for k in ("ce", "kd")]

    def gate(names):
        u, v = [torch.cat([g.flatten() for k, g in zip(params, row) if k in names])
                for row in grads]
        return float((1 + F.cosine_similarity(u, v, dim=0).clamp(-1, 1)) / 2)

    if mode == "global":
        return (gate(set(params)),) * 2
    head = {k for k in params if k.startswith("fc.")}
    return gate(set(params) - head), gate(head)


def route_logits(logits, features, fc, cnn_gate, fc_gate):
    # Zero-valued differences change only the KD backward pass.
    head = fc(features.detach())
    return (logits.detach() + cnn_gate * (logits - logits.detach())
            + (fc_gate - cnn_gate) * (head - head.detach()))


def make_loaders() -> tuple[DataLoader, DataLoader]:
    prepare_cifar100()
    normalize = transforms.Normalize((0.5071, 0.4867, 0.4408), (0.2675, 0.2565, 0.2761))
    weak = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        transforms.ToTensor(), normalize,
    ])
    strong = transforms.Compose([
        transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        PaperRandAugment(2), transforms.ToTensor(), normalize,
    ])
    test_transform = transforms.Compose([transforms.ToTensor(), normalize])
    if CFG.cross_view_kd:
        base = torchvision.datasets.CIFAR100(DATA_DIR, train=True, download=False, transform=None)
        weak_set = CrossViewCIFAR(base, weak, None, is_strong=0)
        strong_set = CrossViewCIFAR(base, strong, weak, is_strong=1)
    else:
        weak_set = torchvision.datasets.CIFAR100(DATA_DIR, train=True, download=False, transform=weak)
        strong_set = torchvision.datasets.CIFAR100(DATA_DIR, train=True, download=False, transform=strong)
        if CFG.bc_mode in PAIR_MODES or CFG.sample_weight_mode in ("teacher_correct_view_shuffled", "view_fixed"):
            weak_set, strong_set = ViewTagged(weak_set, 0), ViewTagged(strong_set, 1)
    test_set = torchvision.datasets.CIFAR100(DATA_DIR, train=CFG.validation, download=False, transform=test_transform)
    if CFG.validation:
        train, val = split_ids(test_set.targets)
        manifest = json.dumps(dict(seed=42, train=train, val=val), separators=(",", ":"))
        (WORK_DIR / "split.json").write_text(manifest)
        weak_set, strong_set = [torch.utils.data.Subset(ds, train) for ds in (weak_set, strong_set)]
        test_set = torch.utils.data.Subset(test_set, val)
    generator = torch.Generator().manual_seed(CFG.seed)
    dataset = ConcatDataset([weak_set, strong_set])
    size = CFG.batch_size
    if CFG.paired:
        if not CFG.validation or size % 2 or CFG.cross_view_kd or CFG.sample_weight_mode != "none":
            raise ValueError("Paired screens require validation and even batch size with same-view KD")
        dataset = PairedViews(weak_set, strong_set)
        size //= 2
    if CFG.kd_route in ("instant", "expiry"):
        dataset = IndexedTrainingSet(dataset)
    train_loader = DataLoader(
        dataset, batch_size=size, shuffle=True,
        num_workers=CFG.num_workers, pin_memory=True, persistent_workers=CFG.num_workers > 0 and not CFG.validation,
        worker_init_fn=seed_worker, generator=generator,
    )
    test_loader = DataLoader(
        test_set, batch_size=CFG.batch_size, shuffle=False, num_workers=CFG.num_workers,
        pin_memory=True, persistent_workers=CFG.num_workers > 0 and not CFG.validation, worker_init_fn=seed_worker,
    )
    return train_loader, test_loader

# %% [markdown]
# ## Streamlined Knowledge Distillation loss
#
# `paper_skd_loss` deliberately matches `Distiller/SKD.py`. In particular, the
# repository first reduces KD/SKD to scalars and then multiplies those scalars by
# the median masks. Keeping that behavior is important for an implementation-level
# reproduction of the reported result.

# %%
def standardize_logits(logits: torch.Tensor) -> torch.Tensor:
    """Per-sample logit standardization (Sun et al., CVPR 2024): zero mean, unit std over the class dimension."""
    return (logits - logits.mean(dim=1, keepdim=True)) / (1e-7 + logits.std(dim=1, keepdim=True))


def kd_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float, per_sample: bool = False) -> torch.Tensor:
    if CFG.logit_std:
        student_logits = standardize_logits(student_logits)
        teacher_logits = standardize_logits(teacher_logits)
    student_log_prob = F.log_softmax(student_logits / temperature, dim=1)
    teacher_prob = F.softmax(teacher_logits / temperature, dim=1)
    per = F.kl_div(student_log_prob, teacher_prob, reduction="none").sum(1) * temperature**2
    return per if per_sample else per.mean()


def gram_reliability_weights(teacher_logits: torch.Tensor, labels: torch.Tensor, r_wrong: float) -> torch.Tensor:
    """RW-DIR: [B, B] symmetric weights W_ij = sqrt(r_i r_j) / mean(sqrt(r_k r_l)), r_i = 1 (teacher correct) or r_wrong."""
    with torch.no_grad():
        correct = teacher_logits.detach().argmax(dim=1).eq(labels)
        r = torch.where(correct, torch.ones_like(teacher_logits[:, 0]), torch.full_like(teacher_logits[:, 0], r_wrong))
        weights = torch.sqrt(r[:, None] * r[None, :])
        return weights / weights.mean().clamp_min(1e-8)


WRONG_KD_STATS = {"removed": 0.0, "full_wrong": 0.0, "n_wrong": 0.0, "n_total": 0.0}


def nckd_per_sample(student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    """(1 - p_T[y]) * KL(p_hat_T || p_hat_S) * T^2 where p_hat is the distribution over the non-target classes (target removed, renormalized).
    Together with the binary target term TCKD it reconstructs the full KL: KL = TCKD + (1 - p_T[y]) * NCKD."""
    if CFG.logit_std:
        student_logits = standardize_logits(student_logits)
        teacher_logits = standardize_logits(teacher_logits)
    target_mask = F.one_hot(labels, student_logits.size(1)).bool()
    teacher_prob_full = F.softmax(teacher_logits / temperature, dim=1)
    nontarget_weight = 1.0 - teacher_prob_full.gather(1, labels.view(-1, 1)).squeeze(1)
    big_neg = -1e9
    student_log = F.log_softmax((student_logits / temperature).masked_fill(target_mask, big_neg), dim=1)
    teacher_prob = F.softmax((teacher_logits / temperature).masked_fill(target_mask, big_neg), dim=1)
    nckd = F.kl_div(student_log, teacher_prob, reduction="none").sum(1)
    return nontarget_weight * nckd * temperature**2


def relation_permutation(size: int, epoch: int, batch: int) -> torch.Tensor:
    """Independent of data/augmentation RNG, replayable across epoch resumes."""
    if size < 3:
        raise ValueError("At least three examples needed to change unordered pairs")
    generator = torch.Generator().manual_seed(CFG.seed + epoch * 1_000_000 + batch)
    identity = torch.arange(size)
    while True:
        order = torch.randperm(size, generator=generator)
        if not torch.equal(order, identity):
            return order


def changed_relations(order: torch.Tensor) -> float:
    # Unchanged unordered edges are pairs of fixed points or two-cycles.
    ids = torch.arange(len(order))
    fixed = order.eq(ids)
    swaps = (order[order].eq(ids) & ~fixed).sum().item()
    n = fixed.sum().item()
    return 1 - (n * (n - 1) + swaps) / (len(order) * (len(order) - 1))


SHRINKAGE = {"shrink01": 0.1, "shrink05": 0.5, "shrink09": 0.9}
METRIC_MODES = (*SHRINKAGE, "teacher_cov")


@torch.no_grad()
def detached_metric(difference, teacher_gram, mode):
    source = teacher_gram if mode == "teacher_cov" else difference
    residual = source - source.mean(dim=0, keepdim=True)
    cov = residual.T @ residual / max(1, len(source) - 1)
    avg = cov.diagonal().mean()
    if mode == "teacher_cov":
        ridge = avg + 1e-9
    else:
        rho = SHRINKAGE[mode]
        cov = (1 - rho) * cov
        ridge = rho * avg + 5e-10
    return cov + ridge * torch.eye(len(cov), device=cov.device), ridge


def paper_skd_loss(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, tik: float, gram_weights: torch.Tensor | None = None
) -> torch.Tensor:
    if CFG.bc_mode in ("centered", "adaptive", "adaptive_detach", *METRIC_MODES):
        student_logits, teacher_logits = student_logits.float(), teacher_logits.float()
        if CFG.bc_mode == "centered":
            student_logits = student_logits - student_logits.mean(dim=1, keepdim=True)
            teacher_logits = teacher_logits - teacher_logits.mean(dim=1, keepdim=True)
    num_classes = student_logits.size(1)
    student_logits = F.normalize(student_logits, p=2, dim=1)
    teacher_logits = F.normalize(teacher_logits, p=2, dim=1)
    gram_divisor = num_classes if CFG.gram_div <= 0 else CFG.gram_div
    difference = (student_logits @ student_logits.T - teacher_logits @ teacher_logits.T) / gram_divisor
    if gram_weights is not None:
        difference = difference * gram_weights
    if CFG.bc_mode == "isotropic":
        residual = difference.detach() - difference.detach().mean(0, keepdim=True)
        scale = residual.square().sum() / (len(residual) * max(1, len(residual)-1))
        return difference.norm(dim=1).mean() / (scale + 5e-10).sqrt()
    if CFG.bc_mode in METRIC_MODES:
        target = teacher_logits @ teacher_logits.T / gram_divisor
        metric, _ = detached_metric(difference, target, CFG.bc_mode)
        factor = torch.linalg.cholesky(metric)
        white = torch.linalg.solve_triangular(factor, difference.T, upper=False)
        return white.norm(dim=0).mean()
    if CFG.bc_mode == "row_l2":
        return difference.norm(dim=1).mean()
    if CFG.bc_mode in ("adaptive", "adaptive_detach", "centered"):
        # Explicit sample covariance supports singleton and degenerate batches.
        residual = difference - difference.mean(dim=0, keepdim=True)
        cov = residual.T @ residual / max(len(residual) - 1, 1)
        if CFG.bc_mode == "adaptive_detach":
            cov = cov.detach()
        ridge = tik if CFG.bc_mode == "centered" else cov.diagonal().mean() + 1e-9
        factor = torch.linalg.cholesky(cov + ridge * torch.eye(len(cov), device=cov.device))
        white = torch.linalg.solve_triangular(factor, difference.T, upper=False)
        return white.norm(dim=0).mean()
    if CFG.bc_mode not in ("legacy", "permuted", "identity", "label_gram"):
        raise ValueError(f"Unknown BC_MODE: {CFG.bc_mode}")
    covariance = torch.cov(difference.T) + tik * torch.eye(difference.size(1), device=difference.device)
    covariance_inv = torch.cholesky_inverse(torch.linalg.cholesky(covariance))
    distances = torch.einsum("bi,ij,bj->b", difference, covariance_inv, difference)
    return torch.sqrt(distances).mean()


LOGIT_STATS = {"student_std": 0.0, "teacher_std": 0.0, "count": 0.0}


def pop_logit_stats() -> dict[str, float]:
    """Mean per-sample std of the RAW student/teacher logits since the last call, then reset."""
    count = max(LOGIT_STATS["count"], 1.0)
    stats = {"student_logit_std": LOGIT_STATS["student_std"] / count, "teacher_logit_std": LOGIT_STATS["teacher_std"] / count}
    for key in LOGIT_STATS:
        LOGIT_STATS[key] = 0.0
    return stats


MASK_STATS = {"selected": 0.0, "selected_correct": 0.0, "rest": 0.0, "rest_correct": 0.0}


def pop_mask_stats() -> dict[str, float]:
    """Teacher top-1 (%) on the KD-selected vs. non-selected samples since the last call, then reset."""
    stats = dict(MASK_STATS)
    for key in MASK_STATS:
        MASK_STATS[key] = 0.0
    total = stats["selected"] + stats["rest"]
    return {
        "teacher_top1_selected": 100.0 * stats["selected_correct"] / max(stats["selected"], 1.0),
        "teacher_top1_rest": 100.0 * stats["rest_correct"] / max(stats["rest"], 1.0),
        "kd_selected_fraction": stats["selected"] / max(total, 1.0),
    }


CURRENT_EPOCH = {"value": 1}  # 1-indexed epoch, used by the DKD warm-up weight
DKD_STATS = {"tckd": 0.0, "nckd": 0.0, "count": 0.0}


def pop_dkd_stats() -> dict[str, float]:
    """Mean unweighted TCKD / NCKD (before alpha, beta and warm-up) since the last call, then reset."""
    count = max(DKD_STATS["count"], 1.0)
    stats = {"dkd_tckd": DKD_STATS["tckd"] / count, "dkd_nckd": DKD_STATS["nckd"] / count}
    for key in DKD_STATS:
        DKD_STATS[key] = 0.0
    return stats


def dkd_terms(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor, track_stats: bool = True
) -> dict[str, torch.Tensor]:
    """Decoupled KD, same maths as mdistiller's `dkd_loss` (TCKD: target vs. rest; NCKD: among non-target classes)."""
    temperature = CFG.temperature
    batch = labels.size(0)
    gt_mask = torch.zeros_like(student_logits).scatter_(1, labels.reshape(-1, 1), 1).bool()
    other_mask = torch.ones_like(student_logits).scatter_(1, labels.reshape(-1, 1), 0).bool()
    pred_student = F.softmax(student_logits / temperature, dim=1)
    pred_teacher = F.softmax(teacher_logits / temperature, dim=1)

    def binary(prob: torch.Tensor) -> torch.Tensor:
        return torch.cat([(prob * gt_mask).sum(1, keepdim=True), (prob * other_mask).sum(1, keepdim=True)], dim=1)

    tckd = F.kl_div(torch.log(binary(pred_student)), binary(pred_teacher), reduction="sum") * temperature**2 / batch
    pred_teacher_rest = F.softmax(teacher_logits / temperature - 1000.0 * gt_mask, dim=1)
    log_pred_student_rest = F.log_softmax(student_logits / temperature - 1000.0 * gt_mask, dim=1)
    nckd = F.kl_div(log_pred_student_rest, pred_teacher_rest, reduction="sum") * temperature**2 / batch
    if track_stats:
        DKD_STATS["tckd"] += tckd.item()
        DKD_STATS["nckd"] += nckd.item()
        DKD_STATS["count"] += 1.0
    return {
        "ce": F.cross_entropy(student_logits, labels),
        "kd": CFG.dkd_alpha * tckd + CFG.dkd_beta * nckd,
        "bc": student_logits.new_zeros(()),
    }


BALANCE_ALPHA = {"balance25": 0.25, "balance50": 0.5}
PAIR_MODES = ("pair_uniform", "pair_soft", "pair_shuffle", *BALANCE_ALPHA, "near8")


def pair_order(view_ids, epoch, batch):
    generator = torch.Generator().manual_seed(CFG.seed + 500_000_000 + epoch * 1_000_000 + batch)
    order = torch.arange(len(view_ids))
    for view in (0, 1):
        ids = torch.where(view_ids.cpu() == view)[0]
        order[ids] = ids[torch.randperm(len(ids), generator=generator)]
    return order


def pair_errors(s, t):
    a, b = F.normalize(s.float()), F.normalize(t.detach().float())
    return (a @ a.T - b @ b.T).square()


def class_groups(errors, labels):
    same = labels[:, None] == labels[None, :]
    for group in (same, ~same):
        mask = torch.triu(group, diagonal=1)
        count = mask.sum()
        yield (errors * mask).sum() / count.clamp_min(1), count


@torch.no_grad()
def neighbor_masks(t, labels):
    z = F.normalize(t.float())
    same = labels[:, None] == labels[None, :]
    scores = (z @ z.T).masked_fill(same, -torch.inf)
    idx = scores.topk(min(8, len(labels)), dim=1).indices
    selected = torch.zeros_like(same).scatter_(1, idx, True)
    near = (selected | selected.T) & ~same
    return tuple(torch.triu(m, diagonal=1) for m in (same, near, ~same & ~near))


def neighbor_groups(errors, t, labels):
    for mask in neighbor_masks(t, labels):
        count = mask.sum()
        yield (errors * mask).sum() / count.clamp_min(1), count


def pair_loss(s, t, labels, order=None):
    errors = pair_errors(s, t)
    if CFG.bc_mode == "near8":
        (intra, ni), (near, nn), (far, nf) = neighbor_groups(errors, t, labels)
        groups = (nn > 0).float() + (nf > 0).float()
        inter = (near + far) / groups.clamp_min(1)
        return (ni * intra + (nn + nf) * inter) / (ni + nn + nf).clamp_min(1)
    if CFG.bc_mode in BALANCE_ALPHA:
        alpha = BALANCE_ALPHA[CFG.bc_mode]
        (intra, ni), (inter, ne) = class_groups(errors, labels)
        wi, we = alpha * (ni > 0), (1 - alpha) * (ne > 0)
        return (wi * intra + we * inter) / (wi + we).clamp_min(1e-12)
    r = torch.ones(len(s), device=s.device)
    if CFG.bc_mode != "pair_uniform":
        r = .1 + .9 * t.detach().float().softmax(1).gather(1, labels[:, None]).flatten()
        if CFG.bc_mode == "pair_shuffle":
            if order is None:
                raise ValueError("Missing within-view permutation")
            r = r[order]
    weights = torch.triu(r[:, None] * r[None, :], diagonal=1)
    return (errors * weights).sum() / weights.sum().clamp_min(1e-12)


def pair_diagnostics(s, t, y, views, losses, fc):
    def gradient(term):
        return torch.autograd.grad(term, fc, retain_graph=True)[0].flatten()

    task = gradient(losses["ce"] + losses["kd"])
    bc = gradient(losses["bc"])
    stats = {"pair_bc_cos": F.cosine_similarity(task, bc, dim=0).item(),
             "pair_ratio": (bc.norm()/task.norm().clamp_min(1e-12)).item()}
    errors = pair_errors(s, t)
    if CFG.bc_mode in BALANCE_ALPHA or CFG.bc_mode == "near8":
        names = ("intra", "near", "far") if CFG.bc_mode == "near8" else ("intra", "inter")
        groups = neighbor_groups(errors, t, y) if CFG.bc_mode == "near8" else class_groups(errors, y)
        for name, (term, count) in zip(names, groups):
            prefix = "pair_" + name
            stats[prefix+"_pairs"] = count.item()
            if count.item():
                g = gradient(term)
                stats[prefix+"_mse"] = term.item()
                stats[prefix+"_norm"] = g.norm().item()
                stats[prefix+"_cos"] = F.cosine_similarity(task, g, dim=0).item()
    confidence = t.detach().softmax(1).gather(1, y[:, None]).flatten()
    for idx, name in enumerate(("weak", "strong")):
        mask = views == idx
        if not mask.any():
            continue
        stats["pair_"+name+"_acc"] = s.detach().argmax(1)[mask].eq(y[mask]).float().mean().item()
        high = confidence >= confidence[mask].median()
        for suffix, group in (("_hi", high), ("_lo", ~high)):
            anchors = mask & group
            if not anchors.any() or len(y) < 2:
                continue
            term = errors[anchors].sum() / (anchors.sum() * (len(y)-1))
            g = gradient(term)
            prefix = "pair_" + name + suffix
            stats[prefix+"_mse"] = term.item()
            stats[prefix+"_norm"] = g.norm().item()
            stats[prefix+"_cos"] = F.cosine_similarity(task, g, dim=0).item()
    return stats


def raw_loss_terms(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor, track_stats: bool = True,
    kd_teacher_logits: torch.Tensor | None = None,
    bc_order: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Unweighted CE / KD / BC terms (KD and BC already include their masks).

    kd_teacher_logits (cross-view KD) replaces ONLY the KD target; masks and BC keep using teacher_logits."""
    bc_teacher = teacher_logits
    # Unit rows give I or same-label Gram. Keep logits for KD and masks.
    if CFG.bc_mode == "identity":
        bc_teacher = torch.eye(len(labels), device=student_logits.device, dtype=student_logits.dtype)
    elif CFG.bc_mode == "label_gram":
        bc_teacher = F.one_hot(labels, student_logits.size(1)).to(student_logits)
    if CFG.bc_mode == "permuted":
        if bc_order is None:
            raise ValueError("BC permutation missing")
        bc_teacher = teacher_logits[bc_order]
    kd_target_logits = teacher_logits if kd_teacher_logits is None else kd_teacher_logits
    if track_stats:
        LOGIT_STATS["student_std"] += student_logits.detach().std(dim=1).mean().item()
        LOGIT_STATS["teacher_std"] += teacher_logits.detach().std(dim=1).mean().item()
        LOGIT_STATS["count"] += 1.0
    if CFG.loss_mode == "dkd":
        return dkd_terms(student_logits, teacher_logits, labels, track_stats)
    teacher_probability = F.softmax(teacher_logits.detach(), dim=1)
    confidence = teacher_probability.max(dim=1).values.detach()
    confidence_threshold = np.percentile(confidence.cpu().numpy().flatten(), 50)
    if CFG.kd_mask_select == "high":
        confidence_mask = confidence.ge(confidence_threshold)
    else:
        confidence_mask = confidence.le(confidence_threshold)
    if track_stats:
        teacher_correct = teacher_logits.detach().argmax(dim=1).eq(labels)
        MASK_STATS["selected"] += confidence_mask.sum().item()
        MASK_STATS["selected_correct"] += (teacher_correct & confidence_mask).sum().item()
        MASK_STATS["rest"] += (~confidence_mask).sum().item()
        MASK_STATS["rest_correct"] += (teacher_correct & ~confidence_mask).sum().item()
    class_confidence = teacher_probability.sum(dim=0).detach()
    class_threshold = np.percentile(class_confidence.cpu().numpy().flatten(), 50)
    class_mask = class_confidence.le(class_threshold)
    if CFG.kd_mask_mode == "per_sample":
        kd_term = (kd_loss(student_logits, kd_target_logits, CFG.temperature, per_sample=True) * confidence_mask).mean()
    else:
        kd_term = (kd_loss(student_logits, kd_target_logits, CFG.temperature) * confidence_mask).mean()
    gram_weights = None
    if CFG.gram_weight_mode == "teacher_correct":
        gram_weights = gram_reliability_weights(teacher_logits, labels, CFG.gram_r_wrong)
        if track_stats:
            GRAM_STATS["wrong"] += (teacher_logits.detach().argmax(dim=1).ne(labels)).sum().item()
            GRAM_STATS["total"] += float(labels.numel())
            GRAM_STATS["w_max"] += gram_weights.max().item()
            GRAM_STATS["w_min"] += gram_weights.min().item()
            GRAM_STATS["batches"] += 1.0
    elif CFG.gram_weight_mode != "none":
        raise ValueError(f"Unknown GRAM_WEIGHT_MODE: {CFG.gram_weight_mode}")
    ce_term = F.cross_entropy(student_logits, labels)
    relation = (pair_loss(student_logits, teacher_logits, labels, bc_order)
                if CFG.bc_mode in PAIR_MODES else paper_skd_loss(student_logits, bc_teacher, CFG.tik, gram_weights))
    terms = {
        "ce": ce_term,
        "kd": kd_term,
        "bc": (relation * class_mask).mean(),
    }
    if CFG.sample_weight_mode != "none" or CFG.kd_route != "none":
        terms["kd_mask_fraction"] = confidence_mask.float().mean()  # no grad: skipped by the gradient probe
    return terms


SHUFFLE_GENERATOR: dict[str, torch.Generator] = {}


def shuffle_within_batch(weights: torch.Tensor) -> torch.Tensor:
    """J2: random permutation of the per-sample weights inside the batch, from a dedicated generator (does not touch the global RNG,
    so data order / augmentation stay identical to the F1 run with the same seed)."""
    if "g" not in SHUFFLE_GENERATOR:
        SHUFFLE_GENERATOR["g"] = torch.Generator().manual_seed(CFG.seed + 12345)
    perm = torch.randperm(weights.numel(), generator=SHUFFLE_GENERATOR["g"]).to(weights.device)
    return weights[perm]


VIEW_SHUFFLE_GENERATOR: dict[str, torch.Generator] = {}
VIEW_STATS = {k: 0.0 for k in ("n0", "n1", "c0", "c1", "w0", "w1", "same", "trust", "trust_on_correct", "batches_skipped")}


def view_stratified_shuffle(weights: torch.Tensor, view_ids: torch.Tensor) -> torch.Tensor:
    """VS1: permute the per-sample weights ONLY among samples of the same view present in this batch (dedicated CPU
    generator, so the global RNG, data order and augmentation are identical to F1b). Views with < 2 samples are untouched.
    The multiset of weights of each view in the batch is preserved exactly."""
    if "g" not in VIEW_SHUFFLE_GENERATOR:
        VIEW_SHUFFLE_GENERATOR["g"] = torch.Generator().manual_seed(CFG.seed + 54321)
    out = weights.clone()
    for view in (0, 1):
        idx = torch.nonzero(view_ids == view, as_tuple=False).flatten()
        if idx.numel() < 2:
            VIEW_STATS["batches_skipped"] += 1.0
            continue
        perm = torch.randperm(idx.numel(), generator=VIEW_SHUFFLE_GENERATOR["g"]).to(idx.device)
        out[idx] = weights[idx[perm]]
    return out


def teacher_correct_weights(teacher_logits: torch.Tensor, labels: torch.Tensor, view_ids: torch.Tensor | None = None) -> torch.Tensor:
    teacher_logits = teacher_logits.detach()
    correct = teacher_logits.argmax(dim=1).eq(labels)
    SAMPLE_WEIGHT_STATS["correct"] += correct.sum().item()
    SAMPLE_WEIGHT_STATS["total"] += float(correct.numel())
    if CFG.sample_weight_mode == "teacher_prob":
        p_label = F.softmax(teacher_logits, dim=1).gather(1, labels.view(-1, 1)).squeeze(1)
        SAMPLE_WEIGHT_STATS["p_label_sum"] += p_label.sum().item()
        return (CFG.sw_distrust + (CFG.sw_trust - CFG.sw_distrust) * p_label).detach()
    if CFG.sample_weight_mode == "view_fixed":
        if view_ids is None:
            raise ValueError("SAMPLE_WEIGHT_MODE=view_fixed needs per-sample view ids from the loader")
        view_ids = view_ids.to(teacher_logits.device)
        weak_w = torch.full_like(teacher_logits[:, 0], CFG.sw_view_weak)
        weights = torch.where(view_ids == 0, weak_w, torch.full_like(weak_w, CFG.sw_view_strong)).detach()
        for view in (0, 1):
            in_view = view_ids == view
            VIEW_STATS[f"n{view}"] += in_view.sum().item()
            VIEW_STATS[f"c{view}"] += (correct & in_view).sum().item()
            VIEW_STATS[f"w{view}"] += weights[in_view].sum().item()
        return weights
    trusted = correct
    if CFG.trust_topk > 1:
        topk = teacher_logits.topk(CFG.trust_topk, dim=1).indices
        trusted = topk.eq(labels.view(-1, 1)).any(dim=1)
        SAMPLE_WEIGHT_STATS["trusted"] += trusted.sum().item()
    trust = torch.full_like(teacher_logits[:, 0], CFG.sw_trust)
    weights = torch.where(trusted, trust, torch.full_like(trust, CFG.sw_distrust)).detach()
    if CFG.sample_weight_mode == "teacher_correct_shuffled":
        shuffled = shuffle_within_batch(weights)
        SAMPLE_WEIGHT_STATS["shuffle_same"] += shuffled.eq(weights).sum().item()
        weights = shuffled
    elif CFG.sample_weight_mode == "teacher_correct_view_shuffled":
        if view_ids is None:
            raise ValueError("SAMPLE_WEIGHT_MODE=teacher_correct_view_shuffled needs per-sample view ids from the loader")
        view_ids = view_ids.to(weights.device)
        shuffled = view_stratified_shuffle(weights, view_ids)
        trust = shuffled.eq(CFG.sw_trust)
        for view in (0, 1):
            in_view = view_ids == view
            VIEW_STATS[f"n{view}"] += in_view.sum().item()
            VIEW_STATS[f"c{view}"] += (correct & in_view).sum().item()
            VIEW_STATS[f"w{view}"] += shuffled[in_view].sum().item()
        VIEW_STATS["same"] += shuffled.eq(weights).sum().item()
        VIEW_STATS["trust"] += trust.sum().item()
        VIEW_STATS["trust_on_correct"] += (trust & correct).sum().item()
        weights = shuffled
    return weights


SAMPLE_WEIGHT_STATS = {"correct": 0.0, "total": 0.0, "p_label_sum": 0.0, "shuffle_same": 0.0, "trusted": 0.0}
BOOST_STATS = {"tckd": 0.0, "kl": 0.0, "n": 0.0}
GRAM_STATS = {"wrong": 0.0, "total": 0.0, "w_max": 0.0, "w_min": 0.0, "batches": 0.0}
CORRECTION_STATS = {"swapped": 0.0, "total": 0.0}


def swap_wrong_teacher_logits(teacher_logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """G1: where argmax(teacher) != label, swap the logits of the predicted class and the true class."""
    top = teacher_logits.argmax(dim=1)
    wrong = top.ne(labels)
    CORRECTION_STATS["swapped"] += wrong.sum().item()
    CORRECTION_STATS["total"] += float(wrong.numel())
    if not bool(wrong.any()):
        return teacher_logits
    rows = torch.arange(teacher_logits.size(0), device=teacher_logits.device)
    logit_top = teacher_logits[rows, top]
    logit_label = teacher_logits[rows, labels]
    corrected = teacher_logits.clone()
    corrected[rows, labels] = torch.where(wrong, logit_top, logit_label)
    corrected[rows, top] = torch.where(wrong, logit_label, logit_top)
    return corrected


def pop_sample_weight_stats() -> dict[str, float]:
    """Share (%) of training samples the teacher classifies correctly (= samples that get KD weight sw_trust)."""
    extra: dict[str, float] = {}
    if CFG.gram_weight_mode != "none":
        batches = max(GRAM_STATS["batches"], 1.0)
        extra["gram_teacher_wrong_pct"] = 100.0 * GRAM_STATS["wrong"] / max(GRAM_STATS["total"], 1.0)
        extra["gram_w_max_mean"] = GRAM_STATS["w_max"] / batches
        extra["gram_w_min_mean"] = GRAM_STATS["w_min"] / batches
        for key in GRAM_STATS:
            GRAM_STATS[key] = 0.0
    if CFG.wrong_kd_mode == "nckd_only":
        extra["wrong_kd_removed_share_pct"] = 100.0 * WRONG_KD_STATS["removed"] / max(WRONG_KD_STATS["full_wrong"], 1e-12)
        extra["wrong_pct"] = 100.0 * WRONG_KD_STATS["n_wrong"] / max(WRONG_KD_STATS["n_total"], 1.0)
        for key in WRONG_KD_STATS:
            WRONG_KD_STATS[key] = 0.0
    if CFG.teacher_correction != "none":
        extra["teacher_swapped_pct"] = 100.0 * CORRECTION_STATS["swapped"] / max(CORRECTION_STATS["total"], 1.0)
        for key in CORRECTION_STATS:
            CORRECTION_STATS[key] = 0.0
    if CFG.sample_weight_mode == "none":
        return extra
    total = max(SAMPLE_WEIGHT_STATS["total"], 1.0)
    stats = {"teacher_train_top1_sw": 100.0 * SAMPLE_WEIGHT_STATS["correct"] / total}
    if CFG.sample_weight_mode == "teacher_prob":
        stats["teacher_p_label_mean"] = SAMPLE_WEIGHT_STATS["p_label_sum"] / total
    if CFG.trust_topk > 1:
        stats["sw_trusted_pct"] = 100.0 * SAMPLE_WEIGHT_STATS["trusted"] / total
    if CFG.correct_boost_part != "full":
        stats["tckd_share_pct"] = 100.0 * BOOST_STATS["tckd"] / max(BOOST_STATS["kl"], 1e-12)
        for key in BOOST_STATS:
            BOOST_STATS[key] = 0.0
    if CFG.sample_weight_mode == "teacher_correct_shuffled":
        stats["sw_shuffle_same_pct"] = 100.0 * SAMPLE_WEIGHT_STATS["shuffle_same"] / total
    if CFG.sample_weight_mode in ("teacher_correct_view_shuffled", "view_fixed"):
        n0, n1 = max(VIEW_STATS["n0"], 1.0), max(VIEW_STATS["n1"], 1.0)
        stats.update({
            "vs_weak_pct": 100.0 * VIEW_STATS["n0"] / total,
            "vs_tacc_weak": 100.0 * VIEW_STATS["c0"] / n0, "vs_tacc_strong": 100.0 * VIEW_STATS["c1"] / n1,
            "vs_w_weak": VIEW_STATS["w0"] / n0, "vs_w_strong": VIEW_STATS["w1"] / n1,
            "vs_same_pct": 100.0 * VIEW_STATS["same"] / total,
            "vs_trust_on_correct_pct": 100.0 * VIEW_STATS["trust_on_correct"] / max(VIEW_STATS["trust"], 1.0),
            "vs_view_skips": VIEW_STATS["batches_skipped"],
        })
        for key in VIEW_STATS:
            VIEW_STATS[key] = 0.0
    stats.update(extra)
    for key in SAMPLE_WEIGHT_STATS:
        SAMPLE_WEIGHT_STATS[key] = 0.0
    return stats


def distillation_losses(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor, kd_teacher_logits: torch.Tensor | None = None,
    view_ids: torch.Tensor | None = None,
    bc_order: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    if kd_teacher_logits is not None and (CFG.loss_mode != "skd" or CFG.sample_weight_mode != "none" or CFG.late_kd_start):
        raise ValueError("CROSS_VIEW_KD is defined only on the plain E4 SKD loss (LOSS_MODE=skd, SAMPLE_WEIGHT_MODE=none)")
    raw = raw_loss_terms(student_logits, teacher_logits, labels, kd_teacher_logits=kd_teacher_logits, bc_order=bc_order)
    if CFG.loss_mode == "dkd":
        warmup = min(CURRENT_EPOCH["value"] / max(CFG.dkd_warmup, 1), 1.0)
        return {"ce": CFG.dkd_ce_weight * raw["ce"], "kd": warmup * raw["kd"], "bc": 0.0 * raw["bc"]}
    if CFG.sample_weight_mode in ("teacher_correct", "teacher_prob", "teacher_correct_shuffled", "teacher_correct_view_shuffled", "view_fixed"):
        if CFG.kd_mask_mode != "scalar":
            raise ValueError("SAMPLE_WEIGHT_MODE is defined on top of KD_MASK_MODE=scalar")
        weights = teacher_correct_weights(teacher_logits, labels, view_ids)
        bc_scale = 1.0
        if CFG.late_kd_start and CURRENT_EPOCH["value"] >= CFG.late_kd_start and CFG.late_kd_scale != 1.0:
            weights = weights * CFG.late_kd_scale
            bc_scale = CFG.late_kd_scale
        ce_per_sample = F.cross_entropy(student_logits, labels, reduction="none")
        kl_per_sample = kd_loss(student_logits, teacher_logits, CFG.temperature, per_sample=True)
        if CFG.wrong_kd_mode == "nckd_only":
            wrong = teacher_logits.detach().argmax(dim=1).ne(labels)
            nckd = nckd_per_sample(student_logits, teacher_logits.detach(), labels, CFG.temperature)
            new_kl = torch.where(wrong, nckd, kl_per_sample)
            WRONG_KD_STATS["removed"] += (kl_per_sample - new_kl).detach()[wrong].sum().item()
            WRONG_KD_STATS["full_wrong"] += kl_per_sample.detach()[wrong].sum().item()
            WRONG_KD_STATS["n_wrong"] += wrong.sum().item()
            WRONG_KD_STATS["n_total"] += float(wrong.numel())
            kl_per_sample = new_kl
        elif CFG.wrong_kd_mode != "full":
            raise ValueError(f"Unknown WRONG_KD_MODE: {CFG.wrong_kd_mode}")
        if CFG.ce_weight_mode == "complement":
            ce_weights = 1.0 - weights
        elif CFG.ce_weight_mode == "fixed":
            ce_weights = torch.full_like(weights, CFG.ce_weight)
        else:
            raise ValueError(f"Unknown CE_WEIGHT_MODE: {CFG.ce_weight_mode}")
        if CFG.correct_boost_part == "full":
            kd_per_sample = weights * kl_per_sample
        elif CFG.correct_boost_part in ("tckd", "nckd"):
            if CFG.wrong_kd_mode != "full" or CFG.late_kd_start or CFG.sample_weight_mode != "teacher_correct":
                raise ValueError("CORRECT_BOOST_PART is defined only on plain F1b (teacher_correct, WRONG_KD_MODE=full, no late KD)")
            nckd_w = nckd_per_sample(student_logits, teacher_logits.detach(), labels, CFG.temperature)
            tckd = kl_per_sample - nckd_w
            BOOST_STATS["tckd"] += tckd.detach().sum().item()
            BOOST_STATS["kl"] += kl_per_sample.detach().sum().item()
            part = tckd if CFG.correct_boost_part == "tckd" else nckd_w
            kd_per_sample = CFG.sw_distrust * kl_per_sample + (weights - CFG.sw_distrust) * part
        else:
            raise ValueError(f"Unknown CORRECT_BOOST_PART: {CFG.correct_boost_part}")
        return {
            "ce": (ce_weights * ce_per_sample).mean(),
            "kd": kd_per_sample.mean() * raw["kd_mask_fraction"],
            "bc": CFG.bc_weight * raw["bc"] if bc_scale == 1.0 else CFG.bc_weight * bc_scale * raw["bc"],
        }
    if CFG.late_kd_start:
        raise ValueError("LATE_KD_START requires SAMPLE_WEIGHT_MODE=teacher_correct or teacher_prob")
    if CFG.correct_boost_part != "full" or CFG.trust_topk != 1 or CFG.ce_weight_mode != "complement":
        raise ValueError("CORRECT_BOOST_PART / TRUST_TOPK / CE_WEIGHT_MODE require SAMPLE_WEIGHT_MODE=teacher_correct")
    if CFG.sample_weight_mode != "none":
        raise ValueError(f"Unknown SAMPLE_WEIGHT_MODE: {CFG.sample_weight_mode}")
    return {
        **({"mask_fraction": raw["kd_mask_fraction"]} if CFG.kd_route != "none" else {}),
        "ce": CFG.ce_weight * raw["ce"],
        "kd": CFG.kd_weight * raw["kd"],
        "bc": CFG.bc_weight * raw["bc"],
    }


GRAD_STATS = {"ce": 0.0, "kd": 0.0, "bc": 0.0, "count": 0.0}
CV_STATS = {"strong": 0.0, "tweak_correct": 0.0, "tstrong_correct": 0.0, "tweak_right_tstrong_wrong": 0.0, "total": 0.0}


def pop_cv_stats() -> dict[str, float]:
    if not CV_STATS["total"]:
        return {}
    n_strong = max(CV_STATS["strong"], 1.0)
    stats = {
        "cv_strong_pct": 100.0 * CV_STATS["strong"] / CV_STATS["total"],
        "cv_tweak_acc_on_strong": 100.0 * CV_STATS["tweak_correct"] / n_strong,     # pairing check: ~98% if paired correctly
        "cv_tstrong_acc_on_strong": 100.0 * CV_STATS["tstrong_correct"] / n_strong,
        "cv_target_changed_pct": 100.0 * CV_STATS["tweak_right_tstrong_wrong"] / n_strong,
    }
    for key in CV_STATS:
        CV_STATS[key] = 0.0
    return stats


def probe_last_layer_grads(
    student: nn.Module, student_logits: torch.Tensor, teacher_logits: torch.Tensor, labels: torch.Tensor,
    kd_teacher_logits: torch.Tensor | None = None,
    bc_order: torch.Tensor | None = None,
) -> None:
    """Accumulate ||d term / d fc.weight||_2 of each UNWEIGHTED term (does not touch the real backward pass)."""
    raw = raw_loss_terms(student_logits, teacher_logits, labels, track_stats=False, kd_teacher_logits=kd_teacher_logits, bc_order=bc_order)
    for name, term in raw.items():
        if not term.requires_grad:
            continue
        grad = torch.autograd.grad(term, student.fc.weight, retain_graph=True, allow_unused=True)[0]
        GRAD_STATS[name] += 0.0 if grad is None else grad.norm().item()
    GRAD_STATS["count"] += 1.0


def pop_grad_stats() -> dict[str, float]:
    count = max(GRAD_STATS["count"], 1.0)
    stats = {f"gradnorm_{name}": GRAD_STATS[name] / count for name in ("ce", "kd", "bc")}
    if CFG.validation and CFG.sample_weight_mode == "none" and CFG.loss_mode == "skd":
        for term, scale in zip(("ce","kd","bc"), (CFG.ce_weight, CFG.kd_weight, CFG.bc_weight)):
            stats["weighted_gradnorm_" + term] = stats["gradnorm_" + term] * scale
        stats["bc_to_ce_kd_norm_sum"] = stats["weighted_gradnorm_bc"] / max(
            stats["weighted_gradnorm_ce"] + stats["weighted_gradnorm_kd"], 1e-12)
        stats["fixed_half_gradnorm_bc"] = stats["gradnorm_bc"] * 0.5
    for key in GRAD_STATS:
        GRAD_STATS[key] = 0.0
    return stats


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, limit_batches: int = 0) -> dict[str, float]:
    model.eval()
    total_loss = total_top1 = total_top5 = total_examples = 0.0
    for batch_index, (images, labels) in enumerate(loader):
        if limit_batches and batch_index >= limit_batches:
            break
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        logits = model(images)
        batch_size = labels.size(0)
        total_loss += F.cross_entropy(logits, labels).item() * batch_size
        predictions = logits.topk(5, dim=1).indices
        matches = predictions.eq(labels[:, None])
        total_top1 += matches[:, :1].sum().item()
        total_top5 += matches.sum().item()
        total_examples += batch_size
    return {
        "loss": total_loss / total_examples,
        "top1": 100.0 * total_top1 / total_examples,
        "top5": 100.0 * total_top5 / total_examples,
    }


# --- Distillation-Oriented Trainer (DOT) ---
# Vendored from megvii-research/mdistiller `mdistiller/engine/dot.py` (MIT license) so the notebook stays self-contained.
# Only change: the unused `torch.optim._functional` import is dropped (it no longer exists in recent PyTorch).
def _check_in(t, tensors):
    for i in tensors:
        if t is i:
            return True
    return False


def _dot_update(params, d_p_list, momentum_buffer_list, kd_grad_buffer, kd_momentum_buffer, kd_params,
                *, weight_decay, momentum, momentum_kd, lr, dampening):
    for i, param in enumerate(params):
        d_p = d_p_list[i]
        if weight_decay != 0:
            d_p = d_p.add(param, alpha=weight_decay)
        if momentum != 0:
            buf = momentum_buffer_list[i]
            if buf is None:
                buf = torch.clone(d_p).detach()
                momentum_buffer_list[i] = buf
            elif _check_in(param, kd_params):
                buf.mul_(momentum).add_(d_p, alpha=1 - dampening)
            else:
                buf.mul_((momentum_kd + momentum) / 2.0).add_(d_p, alpha=1 - dampening)
            d_p = buf
        # update params with task-loss grad
        param.add_(d_p, alpha=-lr)

    for i, (d_p, buf, p) in enumerate(zip(kd_grad_buffer, kd_momentum_buffer, kd_params)):
        # update params with kd-loss grad
        if buf is None:
            buf = torch.clone(d_p).detach()
            kd_momentum_buffer[i] = buf
        elif _check_in(p, params):
            buf.mul_(momentum_kd).add_(d_p, alpha=1 - dampening)
        else:
            if weight_decay != 0:
                d_p = d_p.add(p, alpha=weight_decay)
            buf.mul_((momentum_kd + momentum) / 2.0).add_(d_p, alpha=1 - dampening)
        p.add_(buf, alpha=-lr)


class DistillationOrientedTrainer(torch.optim.Optimizer):
    """Usage per iteration: zero_grad; loss_kd.backward(retain_graph=True); step_kd(); zero_grad; loss_task.backward(); step()."""

    def __init__(self, params, lr, momentum=0, momentum_kd=0, dampening=0, weight_decay=0):
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if momentum < 0.0 or momentum_kd < 0.0:
            raise ValueError("Invalid momentum value")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        defaults = dict(lr=lr, momentum=momentum, momentum_kd=momentum_kd, dampening=dampening, weight_decay=weight_decay)
        self.kd_grad_buffer = []
        self.kd_grad_params = []
        self.kd_momentum_buffer = []
        super().__init__(params, defaults)

    @torch.no_grad()
    def step_kd(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        assert len(self.param_groups) == 1, "Only implemented for one parameter group."
        for group in self.param_groups:
            params_with_grad, d_p_list, momentum_kd_buffer_list = [], [], []
            for p in group["params"]:
                if p.grad is not None:
                    params_with_grad.append(p)
                    d_p_list.append(p.grad)
                    state = self.state[p]
                    momentum_kd_buffer_list.append(state.get("momentum_kd_buffer"))
        self.kd_momentum_buffer = momentum_kd_buffer_list
        self.kd_grad_buffer = d_p_list
        self.kd_grad_params = params_with_grad
        return loss

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        assert len(self.param_groups) == 1, "Only implemented for one parameter group."
        for group in self.param_groups:
            params_with_grad, d_p_list, momentum_buffer_list = [], [], []
            for p in group["params"]:
                if p.grad is not None:
                    params_with_grad.append(p)
                    d_p_list.append(p.grad)
                    momentum_buffer_list.append(self.state[p].get("momentum_buffer"))
            _dot_update(
                params_with_grad, d_p_list, momentum_buffer_list, self.kd_grad_buffer, self.kd_momentum_buffer, self.kd_grad_params,
                weight_decay=group["weight_decay"], momentum=group["momentum"], momentum_kd=group["momentum_kd"],
                lr=group["lr"], dampening=group["dampening"],
            )
            for p, momentum_buffer in zip(params_with_grad, momentum_buffer_list):
                self.state[p]["momentum_buffer"] = momentum_buffer
            for p, momentum_kd_buffer in zip(self.kd_grad_params, self.kd_momentum_buffer):
                self.state[p]["momentum_kd_buffer"] = momentum_kd_buffer
            self.kd_grad_buffer = []
            self.kd_grad_params = []
            self.kd_momentum_buffer = []
        return loss


DOT_STATS = {"cosine": 0.0, "count": 0.0}


def pop_dot_stats() -> dict[str, float]:
    """Mean cosine between the task (CE) and distillation (KD+BC) gradients of ALL parameters, since the last call."""
    stats = {"dot_grad_cosine": DOT_STATS["cosine"] / max(DOT_STATS["count"], 1.0)}
    for key in DOT_STATS:
        DOT_STATS[key] = 0.0
    return stats


def _flat_grad(parameters) -> torch.Tensor:
    return torch.cat([p.grad.detach().reshape(-1) for p in parameters if p.grad is not None])


def centered_units(z):
    return F.normalize(z.float() - z.float().mean(1, keepdim=True), dim=1, eps=1e-6)


def anchor_bank(mode, artifact=None):
    if mode == "random":
        return centered_units(torch.randn(100, 100, generator=torch.Generator().manual_seed(2022)))
    if mode != "prototype":
        return None
    if artifact is None or artifact["split"] != sha256(WORK_DIR / "split.json"):
        raise ValueError("Prototype split mismatch")
    if artifact["teacher"] != sha256(obtain_teacher_checkpoint()) or artifact["counts"] != [450]*100:
        raise ValueError("Teacher or occupancy mismatch")
    bank = torch.tensor(artifact["anchors"], dtype=torch.float32)
    if bank.shape != (100,100) or not torch.allclose(bank.norm(dim=1), torch.ones(100), atol=1e-5):
        raise ValueError("Invalid prototype bank")
    return bank


def class_gram(z):
    columns = z.float() - z.float().mean(0, keepdim=True)
    valid = columns.norm(dim=0) > 1e-6
    v = F.normalize(columns, dim=0, eps=1e-6)
    return v.T @ v, valid


DYNAMIC_MODES = ("dynamic", "dynamic_perm")


def gram_delta(z):
    if len(z) % 2:
        raise ValueError("Missing paired view")
    w, s = F.normalize(z.float(), dim=1).chunk(2)
    return s @ s.T - w @ w.T


def dynamic_loss(s, t, mode, epoch, batch):
    ds, dt = gram_delta(s), gram_delta(t.detach())
    n = len(ds)
    if mode == "dynamic_perm" and n > 2:
        order = relation_permutation(n, epoch, batch).to(dt.device)
        dt = dt[order][:, order]
    return torch.triu((ds-dt).square(), diagonal=1).sum() / max(1, n*(n-1)//2)


@torch.no_grad()
def paired_stats(student, s, t, labels):
    ds, dt = gram_delta(s), gram_delta(t)
    ok = t.argmax(1).eq(labels).float().chunk(2)
    return dict(paired_ids=len(ds), student_delta=ds.norm().item(), teacher_delta=dt.norm().item(),
                delta_cos=F.cosine_similarity(ds.flatten(),dt.flatten(),dim=0).item(),
                weak_acc=ok[0].mean().item(), strong_acc=ok[1].mean().item(),
                teacher_saturated=(t.softmax(1).amax(1)>.99).float().mean().item(),
                bn_var=student.bn1.running_var.mean().item())


def loss4(s, t, mode, bank=None):
    t = t.detach()
    if mode == "class_corr":
        a, va = class_gram(s)
        b, vb = class_gram(t)
        valid = va & vb
        mask = valid[:,None] & valid[None,:]
        mask.fill_diagonal_(False)
        return ((a-b).square()*mask).sum()/mask.sum().clamp_min(1)
    if mode not in ("prototype", "random") or bank is None:
        raise ValueError("Invalid Loss4 configuration")
    return ((centered_units(s)-centered_units(t)) @ bank.detach().T).square().mean()


def probe_loss4(raw, losses, fc, s, t, bank):
    def grad(v):
        return torch.autograd.grad(v, fc, retain_graph=True)[0].flatten()
    task = grad(losses["ce"] + losses["kd"])
    g = grad(raw)
    weighted = g * CFG.loss4_weight
    stats = dict(l4_norm=g.norm().item(), weighted_l4_norm=weighted.norm().item(),
                 l4_ratio=(weighted.norm()/task.norm().clamp_min(1e-12)).item(),
                 l4_cos=F.cosine_similarity(task, weighted, dim=0).item())
    with torch.no_grad():
        for key, z in (("student", s), ("teacher", t)):
            if CFG.loss4_mode in DYNAMIC_MODES or CFG.loss4_mode == "at":
                continue
            if bank is None:
                gram, valid = class_gram(z)
                stats[key+"_valid_cols"] = valid.sum().item()
                stats[key+"_col_var"] = z.var(0, unbiased=False).mean().item()
                ev = torch.linalg.eigvalsh(gram)
                stats[key+"_max_eig"] = ev[-1].item()
                stats[key+"_median_eig"] = ev.median().item()
            else:
                proj = centered_units(z) @ bank.T
                stats[key+"_anchor_std"] = proj.std(unbiased=False).item()
                stats[key+"_anchor_max"] = proj.max(1).values.mean().item()
    return stats


def train_one_epoch(student: nn.Module, teacher: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, bank=None) -> dict[str, float]:
    route = CFG.kd_route
    if route != "none":
        if (route not in ("cnn", "fc", "global", "component", "instant", "expiry")
                or not CFG.validation or CFG.bc_weight or CFG.kd_mask_mode != "scalar"
                or CFG.sample_weight_mode != "none" or CFG.loss4_mode != "none"
                or CFG.paired or CFG.cross_view_kd or CFG.optim_mode != "sgd"
                or CFG.loss_mode == "dkd"):
            raise ValueError("KD routing requires N-B1 validation")
    paired_logs = []
    l4_logs = []
    pair_logs = []
    student.train()
    teacher.eval()
    totals = {"loss": 0.0, "ce": 0.0, "kd": 0.0, "bc": 0.0, "top1": 0.0, "examples": 0.0}
    if CFG.loss4_mode != "none":
        if CFG.optim_mode != "sgd" or CFG.loss4_weight <= 0:
            raise ValueError("Loss4 requires SGD and positive weight")
        totals.update(l4=0., raw_l4=0.)
    progress = tqdm(loader, leave=False)
    for batch_index, batch in enumerate(progress):
        if CFG.limit_train_batches and batch_index >= CFG.limit_train_batches:
            break
        view_ids = None
        if route in ("instant", "expiry"):
            images, labels, ids = batch
        elif CFG.paired:
            images, labels = paired_batch(batch)
        elif CFG.cross_view_kd:
            images, labels, teacher_kd_images, _, is_strong = batch
        elif CFG.bc_mode in PAIR_MODES or CFG.sample_weight_mode in ("teacher_correct_view_shuffled", "view_fixed"):
            images, labels, view_ids = batch
        else:
            images, labels = batch
        images = images.to(DEVICE, non_blocking=True)
        labels = labels.to(DEVICE, non_blocking=True)
        kd_teacher_logits = None
        with torch.no_grad():
            if CFG.loss4_mode == "at":
                teacher_logits, teacher_maps = teacher(images, return_stages=True)
            else:
                teacher_logits = teacher(images)
            if CFG.teacher_correction == "swap":
                teacher_logits = swap_wrong_teacher_logits(teacher_logits, labels)
            elif CFG.teacher_correction != "none":
                raise ValueError(f"Unknown TEACHER_CORRECTION: {CFG.teacher_correction}")
            if CFG.cross_view_kd:
                strong = is_strong.to(DEVICE).bool()
                kd_teacher_logits = teacher_logits.clone()
                if strong.any():
                    weak_view_logits = teacher(teacher_kd_images.to(DEVICE, non_blocking=True)[strong])
                    kd_teacher_logits[strong] = weak_view_logits   # teacher is in eval mode: per-sample, batch-independent
                    tw_ok = weak_view_logits.argmax(1).eq(labels[strong])
                    ts_ok = teacher_logits[strong].argmax(1).eq(labels[strong])
                    CV_STATS["tweak_correct"] += tw_ok.sum().item()
                    CV_STATS["tstrong_correct"] += ts_ok.sum().item()
                    CV_STATS["tweak_right_tstrong_wrong"] += (tw_ok & ~ts_ok).sum().item()
                CV_STATS["strong"] += strong.sum().item()
                CV_STATS["total"] += float(labels.numel())
        if CFG.loss4_mode == "at":
            student_logits, student_maps = student(images, return_stages=True)
        elif route in ("cnn", "fc", "component", "global"):
            student_logits, features = student(images, return_features=True)
        else:
            student_logits = student(images)
        bc_order = None
        if CFG.bc_mode == "pair_shuffle":
            bc_order = pair_order(view_ids, CURRENT_EPOCH["value"], batch_index).to(labels.device)
        if CFG.bc_mode == "permuted":
            order = relation_permutation(len(labels), CURRENT_EPOCH["value"], batch_index)
            totals["changed_relations"] = totals.get("changed_relations", 0.) + len(labels)*changed_relations(order)
            bc_order = order.to(labels.device)
        if CFG.bc_mode in ("centered", "adaptive", "adaptive_detach", *METRIC_MODES) and batch_index % 100 == 0:
            with torch.no_grad():
                z, t = student_logits.detach(), teacher_logits.detach()
                totals["probe_samples"] = totals.get("probe_samples", 0) + 1
                for name, value in (("abs_mean", z.mean(1).abs().mean()), ("norm", z.norm(dim=1).mean())):
                    totals[name] = totals.get(name, 0.) + value.item()
                if CFG.bc_mode in METRIC_MODES:
                    a, b = F.normalize(z), F.normalize(t)
                    divisor = z.size(1) if CFG.gram_div <= 0 else CFG.gram_div
                    target = b @ b.T / divisor
                    metric, ridge = detached_metric(a @ a.T / divisor - target, target, CFG.bc_mode)
                    ev = torch.linalg.eigvalsh(metric)
                    for key, value in (("eig_min", ev[0]), ("eig_med", ev.median()),
                                       ("eig_max", ev[-1]), ("condition", ev[-1]/ev[0]), ("ridge", ridge)):
                        totals[key] = totals.get(key, 0.) + value.item()
                if CFG.bc_mode.startswith("adaptive"):
                    a, b = F.normalize(z), F.normalize(t)
                    d = (a @ a.T - b @ b.T) / z.size(1)
                    ridge = d.var(0).mean() + 1e-9
                    totals["ridge"] = totals.get("ridge", 0.) + ridge.item()
        losses = distillation_losses(student_logits, teacher_logits, labels, kd_teacher_logits=kd_teacher_logits, view_ids=view_ids, bc_order=bc_order)
        if CFG.grad_log_every and batch_index % CFG.grad_log_every == 0:
            if CFG.bc_mode in PAIR_MODES:
                pair_logs.append(pair_diagnostics(student_logits, teacher_logits, labels,
                                                  view_ids.to(labels.device), losses, student.fc.weight))
            probe_last_layer_grads(student, student_logits, teacher_logits, labels, kd_teacher_logits=kd_teacher_logits, bc_order=bc_order)
        if CFG.loss4_mode != "none":
            if CFG.loss4_mode in DYNAMIC_MODES:
                if not CFG.paired:
                    raise ValueError("Dynamic loss requires paired images")
                raw4 = dynamic_loss(student_logits, teacher_logits, CFG.loss4_mode,
                                    CURRENT_EPOCH["value"], batch_index)
            elif CFG.loss4_mode == "at":
                raw4 = attention_transfer(student_maps, teacher_maps)
            else:
                raw4 = loss4(student_logits, teacher_logits, CFG.loss4_mode, bank)
            losses["l4"] = raw4 * CFG.loss4_weight
            totals["raw_l4"] += raw4.item() * len(labels)
            if CFG.grad_log_every and batch_index % CFG.grad_log_every == 0:
                param = student.layer3[-1].conv2.weight if CFG.loss4_mode == "at" else student.fc.weight
                l4_logs.append(probe_loss4(raw4, losses, param, student_logits, teacher_logits, bank))
        if CFG.paired and batch_index % 100 == 0:
            paired_logs.append(paired_stats(student, student_logits, teacher_logits, labels))
        if route != "none":
            fraction = losses.pop("mask_fraction")
            if route in ("instant", "expiry"):
                gap = (student_logits.detach().softmax(1) - teacher_logits.softmax(1))
                paused, restored = loader.dataset.update(ids, gap.gather(1, labels[:, None]).flatten(),
                                                        route == "instant")
                per = kd_loss(student_logits, teacher_logits, CFG.temperature, per_sample=True)
                kd = (per * (~paused).to(per.device)).mean()
                stats = {"paused": paused.float().mean(), "restored": restored.float().mean()}
            else:
                if batch_index % 100 == 0:
                    gates = kd_gates(student, losses, route)
                routed = route_logits(student_logits, features, student.fc, *gates)
                kd = kd_loss(routed, teacher_logits, CFG.temperature)
                stats = dict(zip(("cnn_gate", "fc_gate"), gates))
            losses["kd"] = CFG.kd_weight * fraction * kd
            for key, value in stats.items():
                totals[key] = totals.get(key, 0.) + float(value) * len(labels)
        loss = sum(losses.values())
        if CFG.optim_mode == "dot":
            # DOT: task loss (CE) and distillation loss (KD + BC) get their own backward pass and momentum buffer.
            loss_task = losses["ce"]
            loss_distill = losses["kd"] + losses["bc"]
            optimizer.zero_grad(set_to_none=True)
            loss_distill.backward(retain_graph=True)
            probe_cosine = bool(CFG.grad_log_every) and batch_index % CFG.grad_log_every == 0
            if probe_cosine:
                distill_grad = _flat_grad(student.parameters()).clone()
            optimizer.step_kd()
            optimizer.zero_grad(set_to_none=True)
            loss_task.backward()
            if probe_cosine:
                task_grad = _flat_grad(student.parameters())
                DOT_STATS["cosine"] += F.cosine_similarity(task_grad, distill_grad, dim=0).item()
                DOT_STATS["count"] += 1.0
            optimizer.step()
        else:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        totals["loss"] += loss.item() * batch_size
        for name, value in losses.items():
            totals[name] += value.item() * batch_size
        totals["top1"] += student_logits.argmax(1).eq(labels).sum().item()
        if CFG.bc_mode == "label_gram":
            pairs = labels[:, None].eq(labels).triu(1).sum().item()
            totals["same_label_pairs_per_batch"] = totals.get("same_label_pairs_per_batch", 0.) + pairs * batch_size
        totals["examples"] += batch_size
        progress.set_postfix(loss=f"{loss.item():.3f}")

    samples = totals.pop("probe_samples", 0)
    examples = totals.pop("examples")
    if paired_logs:
        for key in paired_logs[0]:
            totals[key] = examples * float(np.mean([row[key] for row in paired_logs]))
        totals["epoch_images"] = examples * examples
    if l4_logs:
        for key in l4_logs[0]:
            totals[key] = examples * float(np.mean([row[key] for row in l4_logs]))
    if pair_logs:
        keys = ["pair_bc_cos", "pair_ratio"]
        if CFG.bc_mode in BALANCE_ALPHA or CFG.bc_mode == "near8":
            names = ("intra", "near", "far") if CFG.bc_mode == "near8" else ("intra", "inter")
            keys.extend(f"pair_{group}_{stat}" for group in names
                        for stat in ("pairs", "mse", "norm", "cos"))
        for name in ("weak", "strong"):
            keys.append(f"pair_{name}_acc")
            keys.extend(f"pair_{name}_{group}_{stat}" for group in ("hi", "lo")
                        for stat in ("mse", "norm", "cos"))
        for key in keys:
            values = [row[key] for row in pair_logs if key in row]
            totals[key] = examples * float(np.mean(values)) if values else 0.
            totals[key + "_count"] = examples * len(values)
    if samples:
        for key in ("abs_mean", "norm", "ridge", "eig_min", "eig_med", "eig_max", "condition"):
            if key in totals:
                totals[key] *= examples / samples
    return {name: (100.0 * value / examples if name == "top1" else value / examples) for name, value in totals.items()}

# %% [markdown]
# ## Download and verify the released teacher

# %%
TEACHER_URL = "https://raw.githubusercontent.com/HyunJunSik/StreamLined/main/CIFAR-100/Model_Pth/best_model_weights_resnet56.pth"
TEACHER_SHA256 = "2c8c5778c296ebf2bc3b226b5a2e5d4c93345c38676e48bb6e865206cc31d954"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def obtain_teacher_checkpoint() -> Path:
    candidates = [
        Path("/kaggle/input/streamlined-kd-cifar100-assets/best_model_weights_resnet56.pth"),
        Path.cwd() / "CIFAR-100" / "Model_Pth" / "best_model_weights_resnet56.pth",
        Path.cwd().parent / "CIFAR-100" / "Model_Pth" / "best_model_weights_resnet56.pth",
        WORK_DIR / "best_model_weights_resnet56.pth",
    ]
    if CFG.teacher_source == "mdistiller":
        return obtain_mdistiller_teacher()
    if CFG.teacher_arch != "resnet56":
        raise ValueError("TEACHER_SOURCE=skd only ships a ResNet56 teacher; use TEACHER_SOURCE=mdistiller for other teachers")
    if CFG.teacher_source != "skd":
        raise ValueError(f"Unknown TEACHER_SOURCE: {CFG.teacher_source}")
    for candidate in candidates:
        if candidate.exists() and sha256(candidate) == TEACHER_SHA256:
            return candidate
    target = WORK_DIR / "best_model_weights_resnet56.pth"
    print("Downloading released ResNet56 teacher...")
    urllib.request.urlretrieve(TEACHER_URL, target)
    actual_hash = sha256(target)
    if actual_hash != TEACHER_SHA256:
        raise RuntimeError(f"Teacher checkpoint checksum mismatch: {actual_hash}")
    return target


# Standard CRD/mdistiller ResNet56 teacher (72.34% in CRD, 72.41% stored in the checkpoint). Same architecture,
# layer names and CIFAR-100 normalization as ours; only BN `num_batches_tracked` buffers are absent.
MDISTILLER_TAR_URL = "https://github.com/megvii-research/mdistiller/releases/download/checkpoints/cifar_teachers.tar"
MDISTILLER_MEMBER = "cifar_teachers/resnet56_vanilla/ckpt_epoch_240.pth"
MDISTILLER_SHA256 = "4143895c82105da0a73236230db11aee5be39b660fe21e1323037c774f994155"
# Per-architecture mdistiller teachers: (tar member, SHA-256, minimum CIFAR-100 test top-1 that proves a correct weight mapping).
# ResNet110: 74.31% in CRD/mdistiller = the paper's teacher number.
MDISTILLER_TEACHERS = {
    "resnet56": (MDISTILLER_MEMBER, MDISTILLER_SHA256, 72.0),
    "resnet110": ("cifar_teachers/resnet110_vanilla/ckpt_epoch_240.pth",
                  "75dc04faf468c078f1dfa010b51069fa3a8a4b91145379574e05c8e63e7441a9", 74.0),
}
MODEL_FACTORY = {"resnet20": lambda: resnet20(), "resnet32": lambda: resnet32(), "resnet56": lambda: resnet56(), "resnet110": lambda: resnet110()}


def obtain_mdistiller_teacher() -> Path:
    member, expected_hash, _ = MDISTILLER_TEACHERS[CFG.teacher_arch]
    target = WORK_DIR / ("mdistiller_resnet56_vanilla_ckpt_epoch_240.pth" if CFG.teacher_arch == "resnet56"
                         else f"mdistiller_{CFG.teacher_arch}_vanilla_ckpt_epoch_240.pth")
    if not (target.exists() and sha256(target) == expected_hash):
        print(f"Downloading mdistiller {CFG.teacher_arch} teacher (streams the 364 MB cifar_teachers.tar)...")
        with urllib.request.urlopen(MDISTILLER_TAR_URL) as response, tarfile.open(fileobj=response, mode="r|") as archive:
            for member_info in archive:
                if member_info.name == member and member_info.isfile():
                    with archive.extractfile(member_info) as source, target.open("wb") as sink:
                        shutil.copyfileobj(source, sink)
                    break
            else:
                raise RuntimeError(f"{member} not found in {MDISTILLER_TAR_URL}")
    actual_hash = sha256(target)
    if actual_hash != expected_hash:
        raise RuntimeError(f"mdistiller teacher checksum mismatch: {actual_hash}")
    return target


def _torch_load(path: Path):
    try:
        import numpy as np
        try:
            from numpy._core.multiarray import scalar
        except ImportError:
            from numpy.core.multiarray import scalar
        # The CRD checkpoint stores its accuracy as a numpy scalar next to the weights.
        safe = [(scalar, "numpy.core.multiarray.scalar"), scalar, np.dtype, type(np.dtype("float64")), type(np.dtype("float32"))]
        with torch.serialization.safe_globals(safe):
            return torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, AttributeError):
        return torch.load(path, map_location="cpu")


def load_state_dict(path: Path) -> dict[str, torch.Tensor]:
    state = _torch_load(path)
    if isinstance(state, dict) and "model" in state and "optimizer" in state:
        state = state["model"]
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    if any(key.startswith("module.") for key in state):
        state = {key.removeprefix("module."): value for key, value in state.items()}
    return state

# %% [markdown]
# ## Run the 240-epoch experiment

# %%
def run_experiment() -> dict[str, object]:
    split = "val" if CFG.validation else "test"
    score_key = split + "_top1"
    train_loader, test_loader = make_loaders()
    teacher = MODEL_FACTORY[CFG.teacher_arch]().to(DEVICE)
    teacher_state = load_state_dict(obtain_teacher_checkpoint())
    for key, value in teacher.state_dict().items():
        if key.endswith("num_batches_tracked") and key not in teacher_state:
            teacher_state[key] = torch.zeros_like(value)  # BN step counter only; unused in eval mode
    teacher.load_state_dict(teacher_state, strict=True)
    teacher.requires_grad_(False).eval()
    teacher_metrics = evaluate(teacher, test_loader, CFG.limit_eval_batches)
    teacher_name = {"resnet56": "ResNet56", "resnet110": "ResNet110"}.get(CFG.teacher_arch, CFG.teacher_arch)
    print(f"Teacher {teacher_name} ({CFG.teacher_source}): top1={teacher_metrics['top1']:.2f}, top5={teacher_metrics['top5']:.2f}"
          + (f" | student arch {CFG.student_arch}" if CFG.student_arch != "resnet20" else ""))
    min_top1 = MDISTILLER_TEACHERS[CFG.teacher_arch][2] if CFG.teacher_source == "mdistiller" else 0.0
    if not CFG.validation and CFG.teacher_source == "mdistiller" and not CFG.limit_eval_batches and teacher_metrics["top1"] < min_top1:
        raise RuntimeError(f"mdistiller teacher top1 {teacher_metrics['top1']:.2f} < {min_top1}: weight mapping is wrong")

    bank = None
    if CFG.loss4_mode != "none":
        if not CFG.validation:
            raise ValueError("Loss4 screens require validation split")
        artifact = None
        if CFG.loss4_mode == "prototype":
            artifact = json.loads((WORK_DIR / "anchors.json").read_text())
        bank = anchor_bank(CFG.loss4_mode, artifact)
        if bank is not None:
            bank = bank.to(DEVICE)
    # Re-seed after teacher validation so student initialization is independent of loader iteration.
    seed_everything(CFG.seed)
    student = MODEL_FACTORY[CFG.student_arch]().to(DEVICE)
    if CFG.optim_mode == "dot":
        optimizer = DistillationOrientedTrainer(
            student.parameters(), lr=CFG.learning_rate, momentum=CFG.momentum - CFG.dot_delta,
            momentum_kd=CFG.momentum + CFG.dot_delta, weight_decay=CFG.weight_decay,
        )
    else:
        optimizer = torch.optim.SGD(
            student.parameters(), lr=CFG.learning_rate, momentum=CFG.momentum, weight_decay=CFG.weight_decay
        )
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=list(CFG.lr_milestones), gamma=0.1)
    best_top1 = float("-inf")
    best_state = None
    history: list[dict[str, float | int]] = []
    started_at = time.time()

    resume = os.getenv("VALIDATION_RESUME")
    if resume:
        if not CFG.validation:
            raise ValueError("Resume requires validation mode")
        saved = torch.load(resume, map_location="cpu", weights_only=True)
        if saved["config"] != asdict(CFG) or saved["split"] != sha256(WORK_DIR / "split.json"):
            raise ValueError("Incompatible validation checkpoint")
        student.load_state_dict(saved["student"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        history, best_state = saved["history"], saved["best"]
        best_top1 = max(row[score_key] for row in history)
        torch.save(best_state, WORK_DIR / "resnet20_skd_best.pth")
        train_loader.generator.set_state(saved["loader"])
        random.setstate(saved["python_rng"])
        np_state = saved["numpy_rng"]
        np.random.set_state((np_state[0], np.array(np_state[1], dtype="uint32"), *np_state[2:]))
        torch.set_rng_state(saved["cpu_rng"])
        if DEVICE.type == "cuda":
            torch.cuda.set_rng_state_all(saved["gpu_rng"])
    for epoch in range(len(history), CFG.epochs):
        CURRENT_EPOCH["value"] = epoch + 1
        train_metrics = train_one_epoch(student, teacher, train_loader, optimizer, bank)
        test_metrics = evaluate(student, test_loader, CFG.limit_eval_batches)
        row = {
            "epoch": epoch + 1,
            "lr": optimizer.param_groups[0]["lr"],
            **{f"train_{key}": value for key, value in train_metrics.items()},
            **pop_mask_stats(),
            **pop_grad_stats(),
            **pop_logit_stats(),
            **pop_dkd_stats(),
            **pop_dot_stats(),
            **pop_sample_weight_stats(),
            **pop_cv_stats(),
            "elapsed_seconds": time.time() - started_at,
            **{f"{split}_{key}": value for key, value in test_metrics.items()},
        }
        history.append(row)
        print(
            f"epoch {epoch + 1:03d}/{CFG.epochs} | lr={row['lr']:.4g} | "
            f"train top1={row['train_top1']:.2f} | {split} top1={row[score_key]:.2f} | "
            f"best={max(best_top1, row[score_key]):.2f}"
            + (f" | teacher_train_top1={row['teacher_train_top1_sw']:.2f}" if "teacher_train_top1_sw" in row else "")
            + (f" | trusted={row['sw_trusted_pct']:.2f}%" if "sw_trusted_pct" in row else "")
            + (f" | tckd_share={row['tckd_share_pct']:.1f}%" if "tckd_share_pct" in row else "")
            + (f" | p_label={row['teacher_p_label_mean']:.4f}" if "teacher_p_label_mean" in row else "")
            + (f" | teacher_swapped={row['teacher_swapped_pct']:.2f}" if "teacher_swapped_pct" in row else "")
            + (f" | sw_same={row['sw_shuffle_same_pct']:.2f}%" if "sw_shuffle_same_pct" in row else "")
            + (f" | wrong={row['wrong_pct']:.2f}% tckd_removed={row['wrong_kd_removed_share_pct']:.1f}%" if "wrong_kd_removed_share_pct" in row else "")
            + (f" | gram_wrong={row['gram_teacher_wrong_pct']:.2f}% W[{row['gram_w_min_mean']:.3f},{row['gram_w_max_mean']:.3f}]" if "gram_teacher_wrong_pct" in row else "")
            + (f" | vs weak={row['vs_weak_pct']:.1f}% Tacc w/s={row['vs_tacc_weak']:.2f}/{row['vs_tacc_strong']:.2f} w w/s={row['vs_w_weak']:.4f}/{row['vs_w_strong']:.4f} same={row['vs_same_pct']:.1f}% trust_on_correct={row['vs_trust_on_correct_pct']:.1f}% skips={row['vs_view_skips']:.0f}" if "vs_weak_pct" in row else "")
            + (f" | cv strong={row['cv_strong_pct']:.1f}% Tweak_acc={row['cv_tweak_acc_on_strong']:.2f} Tstrong_acc={row['cv_tstrong_acc_on_strong']:.2f} target_fixed={row['cv_target_changed_pct']:.2f}%" if "cv_strong_pct" in row else "")
            + (f" | gradnorm ce/kd/bc={row['gradnorm_ce']:.3f}/{row['gradnorm_kd']:.3f}/{row['gradnorm_bc']:.4f}" if "gradnorm_bc" in row else "")
        )
        if test_metrics["top1"] > best_top1:
            best_top1 = test_metrics["top1"]
            best_state = copy.deepcopy({key: value.detach().cpu() for key, value in student.state_dict().items()})
            torch.save(best_state, WORK_DIR / "resnet20_skd_best.pth")
        checkpoint = {"epoch": epoch + 1, "student": student.state_dict(),
                      "optimizer": optimizer.state_dict(), "history": history}
        if CFG.validation:
            scheduler.step()
            np_state = np.random.get_state()
            checkpoint.update(config=asdict(CFG), split=sha256(WORK_DIR / "split.json"),
                              best=best_state, scheduler=scheduler.state_dict(),
                              loader=train_loader.generator.get_state(), python_rng=random.getstate(),
                              numpy_rng=(np_state[0], np_state[1].tolist(), *np_state[2:]),
                              cpu_rng=torch.get_rng_state(), gpu_rng=torch.cuda.get_rng_state_all())
        torch.save(checkpoint, WORK_DIR / "last_checkpoint.pt")
        if not CFG.validation:
            scheduler.step()

    if best_state is None:
        raise RuntimeError("Training did not produce a checkpoint")
    student.load_state_dict(best_state)
    final_metrics = evaluate(student, test_loader, CFG.limit_eval_batches)
    elapsed_seconds = time.time() - started_at

    history_path = WORK_DIR / "history.csv"
    with history_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    summary: dict[str, object] = {
        "config": asdict(CFG),
        "teacher_metrics": teacher_metrics,
        "best_student_metrics": final_metrics,
        "best_student_top1_during_training": best_top1,
        "elapsed_seconds": elapsed_seconds,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated() if DEVICE.type == "cuda" else 0,
        "artifacts": ["resnet20_skd_best.pth", "last_checkpoint.pt", "history.csv", "summary.json"],
    }
    if CFG.validation:
        scores = [row[score_key] for row in history]
        summary.update(split_sha256=sha256(WORK_DIR / "split.json"),
                       best_val_epoch=scores.index(max(scores)) + 1,
                       best_val=max(scores), final_val=scores[-1],
                       tail10_val=float(np.mean(scores[-10:])),
                       checkpoint_sha256=sha256(WORK_DIR / "resnet20_skd_best.pth"))
        summary["artifacts"].append("split.json")
    if CFG.loss4_mode == "prototype":
        summary.update(anchor_sha256=sha256(WORK_DIR / "anchors.json"), occupancy=artifact["counts"])
        summary["artifacts"].append("anchors.json")
    with (WORK_DIR / "summary.json").open("w") as stream:
        json.dump(summary, stream, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    SUMMARY = run_experiment()
