import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torchvision import transforms as T

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from corruption import CONDITIONS, MEAN, STD, corruption_parameters, transform_query
from report_results import collect_runs, summarise
from evaluate_robustness import OFFICIAL_SHA256, validate_checkpoint_metadata


def test_clean_matches_original_transform():
    image = Image.fromarray(np.random.default_rng(3).integers(0, 256, (180, 370, 3), dtype=np.uint8))
    original = T.Compose([T.Resize((320, 320), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
                          T.ToTensor(), T.Normalize(MEAN, STD)])
    assert torch.equal(transform_query(image, "query/0.jpg", "clean"), original(image))


def test_prespecified_condition_count():
    assert len(CONDITIONS) == 10
    assert len([condition for condition in CONDITIONS if condition != "clean"]) == 9


def test_mask_is_fixed_and_actual_area_is_recorded():
    p = corruption_parameters("query/0.jpg", "occlusion_30", 16)
    assert p == corruption_parameters("query/0.jpg", "occlusion_30", 16)
    assert p != corruption_parameters("query/1.jpg", "occlusion_30", 16)
    assert abs(p["realized_area_fraction"] - 0.30) < 0.002
    image = Image.new("RGB", (320, 320), (255, 255, 255))
    tensor = transform_query(image, "query/0.jpg", "occlusion_30", 16)
    assert (tensor[:, p["top"]:p["top"]+p["height"], p["left"]:p["left"]+p["width"]] == 0).all()
    pixels_masked = (tensor == 0).all(0).sum().item()
    assert pixels_masked == p["height"] * p["width"]


@pytest.mark.parametrize("condition", list(CONDITIONS))
def test_all_conditions_repeat_exactly(condition):
    image = Image.fromarray(np.random.default_rng(2).integers(0, 256, (190, 310, 3), dtype=np.uint8))
    one = transform_query(image, "query/0.jpg", condition, 99)
    two = transform_query(image, "query/0.jpg", condition, 99)
    assert torch.equal(one, two)
    assert one.shape == (3, 320, 320)
    assert torch.isfinite(one).all()


def fake_run(name="official", seed=None):
    return {"name": name, "training_seed": seed, "dataset": "SPEDTEST", "evaluation_manifest_sha256": "123",
            "precision": "float32", "interpolation": "bilinear", "input_size": [320, 320],
            "torch": "test", "torchvision": "test", "gallery_corrupted": False,
            "recall_percent": {"clean": {"R@1": 80., "R@5": 90., "R@10": 95.},
                               "occlusion_30": {"R@1": 60., "R@5": 70., "R@10": 75.}},
            "drop_from_clean_pp": {"clean": {"R@1": 0., "R@5": 0., "R@10": 0.},
                                   "occlusion_30": {"R@1": 20., "R@5": 20., "R@10": 20.}}}


def test_report_rejects_different_masks_and_duplicate_training_runs(tmp_path):
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    base = fake_run()
    a.write_text(json.dumps(base))
    changed = copy.deepcopy(base)
    changed.update(name="original_ft", evaluation_manifest_sha256="different")
    b.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="manifest"):
        collect_runs([a, b])
    with pytest.raises(ValueError, match="Duplicate"):
        collect_runs([a, a])


def test_single_seed_does_not_invent_standard_deviation():
    summary = summarise([fake_run()])
    clean = summary["arms"]["official"]["conditions"]["clean"]["R@1"]
    assert clean["sample_std_pp"] is None


def test_deltas_have_correct_direction():
    a, b = fake_run("original_ft", 1), fake_run("augmented_ft", 1)
    b["recall_percent"]["occlusion_30"]["R@1"] = 65.
    summary = summarise([a, b])
    assert summary["comparisons"]["augmented_ft_minus_original_ft_pp"]["occlusion_30"]["R@1"] == 5.


def test_checkpoint_cannot_mislabel_smoke_or_unfinished_runs():
    config = {"variant": "extra", "seed": 3, "target_steps": 10, "run_kind": "controlled_fine_tuning",
              "initial_checkpoint_sha256": OFFICIAL_SHA256}
    payload = {"config": config, "progress": {"completed": True, "global_step": 10}}
    payload["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    assert validate_checkpoint_metadata(payload, "finetuned", "augmented_ft", 3) == config
    with pytest.raises(ValueError, match="variant"):
        validate_checkpoint_metadata(payload, "finetuned", "original_ft", 3)
    with pytest.raises(ValueError, match="official"):
        validate_checkpoint_metadata(payload, "finetuned", "official")
    payload["progress"]["completed"] = False
    with pytest.raises(ValueError, match="endpoint"):
        validate_checkpoint_metadata(payload, "finetuned", "augmented_ft", 3)
    payload["progress"]["completed"] = True
    config["run_kind"] = "smoke_test"
    payload["config_sha256"] = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    with pytest.raises(ValueError, match="Smoke"):
        validate_checkpoint_metadata(payload, "finetuned", "augmented_ft", 3)
