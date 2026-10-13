"""Frozen teacher construction and FP32 feature matching helpers."""
from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path
import sys

import torch
from torch.nn import functional as F

ROOT = Path(os.environ.get("VPR_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "stage02_augmentation_baseline"))
from train_state import restore_rng, rng_state


def frozen_teacher(loader, checkpoint, device):
    """Loading a teacher must not shift student/dropout RNG, including CUDA."""
    previous = rng_state()
    try:
        teacher = loader(checkpoint, device)
        teacher.requires_grad_(False)
        teacher.eval()
        return teacher
    finally:
        restore_rng(previous)


@torch.no_grad()
def teacher_descriptors(teacher, images):
    if teacher.training or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError("Teacher must remain frozen and in eval mode")
    # Explicitly disable any surrounding autocast: fixed targets use FP32.
    with torch.autocast(device_type=images.device.type, enabled=False):
        return teacher(images.float()).float()


def cosine_feature_loss(student, teacher):
    if student.shape != teacher.shape or student.ndim != 2:
        raise ValueError("Teacher and student must have matching [batch, feature] descriptors")
    return (1.0 - F.cosine_similarity(student.float(), teacher.detach().float(), dim=1)).mean()


def combine_losses(metric_loss, student, teacher, weight):
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("Distillation weight must be finite and non-negative")
    if weight == 0:
        # Return the same tensor; do not change arithmetic or computation graph.
        return metric_loss, None
    if teacher is None:
        raise ValueError("A nonzero distillation weight requires teacher descriptors")
    distill = cosine_feature_loss(student, teacher)
    return metric_loss + weight * distill, distill


def model_state_sha256(model):
    """Fingerprint parameters AND buffers, including BatchNorm running stats."""
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        cpu = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(cpu.dtype).encode("ascii"))
        digest.update(str(tuple(cpu.shape)).encode("ascii"))
        digest.update(cpu.numpy().tobytes())
    return digest.hexdigest()
