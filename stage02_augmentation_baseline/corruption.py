"""Prespecified deterministic query corruptions, applied after 320px resize.

No image is modified on disk. Gallery images always use the clean transform.
These benchmark severities are experimental conditions, not tuned parameters.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np
from PIL import Image
from torchvision import transforms as T
from torchvision.transforms import functional as F

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
CONDITIONS = {
    "clean": {"kind": "clean"},
    "occlusion_10": {"kind": "occlusion", "area_fraction": 0.10},
    "occlusion_30": {"kind": "occlusion", "area_fraction": 0.30},
    "occlusion_50": {"kind": "occlusion", "area_fraction": 0.50},
    "blur_1": {"kind": "blur", "sigma_pixels": 1.0, "kernel_size": 21},
    "blur_2": {"kind": "blur", "sigma_pixels": 2.0, "kernel_size": 21},
    "blur_3": {"kind": "blur", "sigma_pixels": 3.0, "kernel_size": 21},
    "brightness_050": {"kind": "brightness", "factor": 0.50},
    "brightness_075": {"kind": "brightness", "factor": 0.75},
    "brightness_125": {"kind": "brightness", "factor": 1.25},
}


def corruption_parameters(query_id: str, condition: str, seed: int = 20261012, size: int = 320):
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition: {condition}")
    params = {"condition": condition, **CONDITIONS[condition], "size": [size, size]}
    if params["kind"] == "occlusion":
        # Stable across machines, processes, workers, checkpoints and training seeds.
        digest = hashlib.sha256(f"{seed}|{query_id}|{condition}".encode()).digest()
        rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
        height = max(1, round(size * math.sqrt(params["area_fraction"])))
        width = max(1, round(size * size * params["area_fraction"] / height))
        top = int(rng.integers(0, size - height + 1))
        left = int(rng.integers(0, size - width + 1))
        params.update(top=top, left=left, height=height, width=width,
                      realized_area_fraction=height * width / (size * size),
                      fill="ImageNet channel mean; zero after normalization")
    return params


def transform_query(image: Image.Image, query_id: str, condition: str, seed: int = 20261012):
    image = F.resize(image.convert("RGB"), [320, 320], interpolation=T.InterpolationMode.BILINEAR,
                     antialias=True)
    params = corruption_parameters(query_id, condition, seed)
    # Clean is byte-for-byte the same transform sequence as Stage 1.
    if params["kind"] == "blur":
        image = F.gaussian_blur(image, params["kernel_size"], params["sigma_pixels"])
    elif params["kind"] == "brightness":
        image = F.adjust_brightness(image, params["factor"])
    tensor = F.to_tensor(image)
    if params["kind"] == "occlusion":
        t, l, h, w = (params[key] for key in ("top", "left", "height", "width"))
        tensor[:, t:t+h, l:l+w] = tensor.new_tensor(MEAN)[:, None, None]
    return F.normalize(tensor, MEAN, STD)


def preview_image(tensor):
    unnormalized = tensor * tensor.new_tensor(STD)[:, None, None] + tensor.new_tensor(MEAN)[:, None, None]
    return F.to_pil_image(unnormalized.clamp(0, 1))
