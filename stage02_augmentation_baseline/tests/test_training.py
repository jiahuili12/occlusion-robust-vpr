"""Tests target fairness and genuine resumability, not just tensor shapes."""
import copy
import sys
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_data import MatchedAugmentation, PlaceBatchSampler
from train_state import atomic_save, make_checkpoint, restore_checkpoint


def places():
    return [{"place_key": str(i), "images": [f"{i}_{j}.jpg" for j in range(6)]} for i in range(12)]


def test_sampler_distinct_places_views_and_exact_mid_epoch_resume():
    full = list(PlaceBatchSampler(places(), 4, 4, seed=42, epoch=3))
    resumed = list(PlaceBatchSampler(places(), 4, 4, seed=42, epoch=3, start_batch=1))
    assert resumed == full[1:]
    assert full != list(PlaceBatchSampler(places(), 4, 4, seed=43, epoch=3))
    for batch in full:
        assert len(batch) == 16
        assert len(set(x[0] for x in batch)) == 4
        assert len(set((x[0], x[1]) for x in batch)) == 16
    torch.rand(500)  # unrelated model/augmentation draws cannot shift the sampler
    assert full == list(PlaceBatchSampler(places(), 4, 4, seed=42, epoch=3))


def augmentation_config():
    return {"image_size": [32, 32], "original_randaugment_ops": 3,
            "extra_brightness": {"factor": [.6, 1.4], "probability": 1.},
            "extra_blur": {"kernel_size": 5, "sigma": [.2, 2.], "probability": 1.},
            "extra_occlusion": {"probability": 1., "area_fraction": [.05, .3],
                                "aspect_ratio": [.5, 2.], "fill": .5},
            "normalization": {"mean": [.485, .456, .406], "std": [.229, .224, .225]}}


def test_augmentation_arms_share_base_and_do_not_shift_model_rng():
    config = augmentation_config()
    original, extra = MatchedAugmentation("original", config), MatchedAugmentation("extra", config)
    image = Image.fromarray(np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3))
    torch.manual_seed(987)
    before = torch.get_rng_state().clone()
    for seed in [1, 2, 3]:
        assert np.array_equal(original.base_image(image, seed), extra.base_image(image, seed))
        assert not torch.equal(original(image, seed), extra(image, seed))
        assert torch.equal(extra(image, seed), extra(image, seed))
    assert torch.equal(before, torch.get_rng_state())


def training_step(model, optimizer, scaler):
    optimizer.zero_grad(set_to_none=True)
    # Random inputs and dropout verify RNG restoration as well as SGD momentum.
    x, y = torch.randn(5, 4), torch.randn(5, 2)
    loss = (model(x) - y).square().mean()
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()


def test_resume_matches_uninterrupted_optimizer_and_rng(tmp_path):
    torch.manual_seed(42)
    model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(.2), torch.nn.Linear(8, 2))
    optimizer = torch.optim.SGD(model.parameters(), lr=.01, momentum=.9)
    scaler = torch.amp.GradScaler("cuda", enabled=False)
    config = {"variant": "original", "seed": 42}
    training_step(model, optimizer, scaler)
    path = tmp_path / "last.ckpt"
    atomic_save(make_checkpoint(model, optimizer, scaler, config, {"global_step": 1}), path)
    training_step(model, optimizer, scaler)
    expected = copy.deepcopy(model.state_dict())
    torch.rand(500)
    recovered = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Dropout(.2), torch.nn.Linear(8, 2))
    recovered_optim = torch.optim.SGD(recovered.parameters(), lr=.01, momentum=.9)
    recovered_scaler = torch.amp.GradScaler("cuda", enabled=False)
    assert restore_checkpoint(path, recovered, recovered_optim, recovered_scaler, config)["global_step"] == 1
    training_step(recovered, recovered_optim, recovered_scaler)
    for key, value in expected.items():
        assert torch.equal(value, recovered.state_dict()[key])
    with pytest.raises(ValueError, match="configuration differs"):
        restore_checkpoint(path, recovered, recovered_optim, recovered_scaler, {"variant": "extra", "seed": 42})
