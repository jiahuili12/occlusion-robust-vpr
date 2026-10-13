"""Candidate training transforms; no training or model evaluation happens here.

The original MixVPR recipe already uses RandAugment. Both variants keep it;
only `extra` adds controlled occlusion, blur and brightness disturbances.
These parameters are a starting configuration, not a validated optimum.
"""
from __future__ import annotations

import json
from pathlib import Path

from torchvision import transforms as T

DEFAULT_CONFIG = Path(__file__).resolve().parent / "configs/augmentation.json"


def load_config(path=DEFAULT_CONFIG):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def build_train_transform(variant="original", config=None):
    if variant not in {"original", "extra"}:
        raise ValueError("variant must be original or extra")
    config = config or load_config()
    operations = [
        T.Resize(tuple(config["image_size"]), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
        T.RandAugment(num_ops=config["original_randaugment_ops"], interpolation=T.InterpolationMode.BILINEAR),
    ]
    if variant == "extra":
        brightness, blur = config["extra_brightness"], config["extra_blur"]
        operations.extend([
            T.RandomApply([T.ColorJitter(brightness=tuple(brightness["factor"]))], p=brightness["probability"]),
            T.RandomApply([T.GaussianBlur(blur["kernel_size"], sigma=tuple(blur["sigma"]))], p=blur["probability"]),
        ])
    operations.append(T.ToTensor())
    if variant == "extra":
        occlusion = config["extra_occlusion"]
        # Apply before normalization: fill=0.5 means a mid-grey occluder in RGB.
        operations.append(T.RandomErasing(
            p=occlusion["probability"], scale=tuple(occlusion["area_fraction"]),
            ratio=tuple(occlusion["aspect_ratio"]), value=occlusion["fill"],
        ))
    operations.append(T.Normalize(**config["normalization"]))
    return T.Compose(operations)
