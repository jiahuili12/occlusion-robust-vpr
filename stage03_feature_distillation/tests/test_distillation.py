from __future__ import annotations

import json
import os
from pathlib import Path
import random
import sys

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn

STAGE = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("VPR_PROJECT_ROOT", STAGE.parent))
sys.path.insert(0, str(STAGE))
sys.path.insert(0, str(ROOT / "stage02_augmentation_baseline"))
from paired_data import PairedAugmentation, PairedPlaceViews
from train_data import MatchedAugmentation
from train_state import restore_rng, rng_state
from distillation import (combine_losses, cosine_feature_loss, frozen_teacher,
                          model_state_sha256, teacher_descriptors)


@pytest.fixture
def augmentation():
    return json.loads((ROOT / "stage02_augmentation_baseline/configs/augmentation.json").read_text())


@pytest.fixture
def example_image():
    # Nonconstant synthetic texture makes blur, geometry and brightness visible.
    return Image.fromarray(np.random.default_rng(42).integers(0, 256, size=(340, 360, 3), dtype=np.uint8))


def test_paired_student_is_exact_stage2_and_teacher_preextra(augmentation, example_image):
    paired, original, extra = (PairedAugmentation(augmentation),
                               MatchedAugmentation("original", augmentation),
                               MatchedAugmentation("extra", augmentation))
    num_different = 0
    for seed in range(20):
        student, teacher = paired(example_image, seed)
        assert torch.equal(student, extra(example_image, seed))
        assert torch.equal(teacher, original(example_image, seed))
        num_different += not torch.equal(student, teacher)
    assert num_different > 0


def test_pairing_leaves_random_streams_unchanged(augmentation, example_image):
    state = rng_state()
    expected = (torch.rand(5), random.random(), np.random.rand(5))
    restore_rng(state)
    PairedAugmentation(augmentation)(example_image, 33)
    actual = (torch.rand(5), random.random(), np.random.rand(5))
    assert torch.equal(expected[0], actual[0])
    assert expected[1] == actual[1]
    np.testing.assert_array_equal(expected[2], actual[2])


def test_paired_dataset_uses_same_source_image(augmentation, example_image, tmp_path):
    path = tmp_path / "view.png"
    example_image.save(path)
    transform = PairedAugmentation(augmentation)
    dataset = PairedPlaceViews([{"images": [str(path)]}], transform)
    student, teacher, label = dataset[(0, 0, 1234)]
    expected = transform(example_image, 1234)
    assert label == 0
    assert torch.equal(student, expected[0])
    assert torch.equal(teacher, expected[1])


def toy_loader(_checkpoint, device):
    random.random()
    np.random.rand()
    return nn.Sequential(nn.Linear(4, 6), nn.BatchNorm1d(6), nn.Dropout(.5)).to(device)


def test_teacher_loading_preserves_all_cpu_rng():
    state = rng_state()
    expected = (torch.rand(5), random.random(), np.random.rand(5))
    restore_rng(state)
    frozen_teacher(toy_loader, None, "cpu")
    actual = (torch.rand(5), random.random(), np.random.rand(5))
    assert torch.equal(expected[0], actual[0])
    assert expected[1] == actual[1]
    np.testing.assert_array_equal(expected[2], actual[2])


def test_teacher_frozen_no_grad_no_batchnorm_update():
    teacher = frozen_teacher(toy_loader, None, "cpu")
    assert not teacher.training
    assert all(not x.requires_grad for x in teacher.parameters())
    before = model_state_sha256(teacher)
    inputs = torch.rand(3, 4, requires_grad=True)
    target = teacher_descriptors(teacher, inputs)
    assert not target.requires_grad
    student = torch.rand(3, 6, requires_grad=True)
    cosine_feature_loss(student, target).backward()
    assert student.grad is not None
    assert inputs.grad is None
    assert all(x.grad is None for x in teacher.parameters())
    assert model_state_sha256(teacher) == before
    teacher.train()
    with pytest.raises(ValueError, match="eval"):
        teacher_descriptors(teacher, inputs)


def test_zero_weight_returns_exact_metric_tensor_and_gradient():
    source = torch.rand(4, 5)
    baseline = source.clone().requires_grad_(True)
    student = source.clone().requires_grad_(True)
    base_loss = baseline.square().mean()
    metric_loss = student.square().mean()
    loss, distill = combine_losses(metric_loss, student, None, 0.)
    assert loss is metric_loss
    assert distill is None
    base_loss.backward()
    loss.backward()
    assert torch.equal(loss, base_loss)
    assert torch.equal(student.grad, baseline.grad)


def test_cosine_loss_is_normalized_detached_and_weighted():
    student = torch.tensor([[2., 0.], [0., 3.]], requires_grad=True)
    target = torch.tensor([[5., 0.], [7., 0.]], requires_grad=True)
    metric = student.square().mean()
    loss, distill = combine_losses(metric, student, target, .2)
    assert torch.allclose(distill, torch.tensor(.5))
    assert torch.allclose(loss, metric + .1)
    loss.backward()
    assert target.grad is None
    assert student.grad is not None


@pytest.mark.parametrize("weight", [-1., float("nan"), float("inf")])
def test_invalid_weight_rejected(weight):
    with pytest.raises(ValueError, match="non-negative"):
        combine_losses(torch.tensor(0.), torch.zeros(2, 3), None, weight)


def test_state_hash_includes_buffers():
    model = nn.BatchNorm1d(3)
    before = model_state_sha256(model)
    model.running_mean[0] = 1.
    assert model_state_sha256(model) != before
