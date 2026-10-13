"""Deterministic P-places x K-views sampling and matched augmentation streams.

The two training arms receive the same images, ordering, and base RandAugment
draws. Extra perturbations use a separate per-image stream and cannot shift the
next image's RandAugment or the model's dropout RNG.
"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, Sampler
from torchvision import transforms as T


def stable_seed(*parts):
    text = "|".join(map(str, parts)).encode()
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "little") % (2**63 - 1)


@contextmanager
def isolated_cpu_rng(seed):
    """Restore all CPU RNG states; never reseed CUDA's dropout stream."""
    torch_state, py_state, numpy_state = torch.get_rng_state(), random.getstate(), np.random.get_state()
    try:
        torch.set_rng_state(torch.Generator().manual_seed(seed).get_state())
        random.seed(seed)
        np.random.seed(seed % (2**32))
        yield
    finally:
        torch.set_rng_state(torch_state)
        random.setstate(py_state)
        np.random.set_state(numpy_state)


class MatchedAugmentation:
    def __init__(self, variant, config):
        if variant not in {"original", "extra"}:
            raise ValueError("Unknown augmentation variant")
        self.variant = variant
        self.base = T.Compose([
            T.Resize(tuple(config["image_size"]), interpolation=T.InterpolationMode.BILINEAR, antialias=True),
            T.RandAugment(num_ops=config["original_randaugment_ops"], interpolation=T.InterpolationMode.BILINEAR),
        ])
        brightness, blur, occlusion = (config[k] for k in ("extra_brightness", "extra_blur", "extra_occlusion"))
        self.extra_pil = T.Compose([
            T.RandomApply([T.ColorJitter(brightness=tuple(brightness["factor"]))], p=brightness["probability"]),
            T.RandomApply([T.GaussianBlur(blur["kernel_size"], sigma=tuple(blur["sigma"]))], p=blur["probability"]),
        ])
        self.extra_tensor = T.RandomErasing(p=occlusion["probability"], scale=tuple(occlusion["area_fraction"]),
                                          ratio=tuple(occlusion["aspect_ratio"]), value=occlusion["fill"])
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(**config["normalization"])

    def base_image(self, image, seed):
        with isolated_cpu_rng(stable_seed(seed, "base")):
            return self.base(image)

    def __call__(self, image, seed):
        image = self.base_image(image, seed)
        with isolated_cpu_rng(stable_seed(seed, "extra")):
            if self.variant == "extra":
                image = self.extra_pil(image)
            image = self.to_tensor(image)
            if self.variant == "extra":
                image = self.extra_tensor(image)
        return self.normalize(image)


def read_places(path, images_per_place=4):
    manifest = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    places = manifest["places"]
    if not places:
        raise ValueError("Training manifest is empty")
    keys, seen_images = set(), set()
    for place in places:
        key = str(place["place_key"])
        if key in keys:
            raise ValueError(f"Duplicate place key: {key}")
        keys.add(key)
        paths = place["images"]
        if len(paths) < images_per_place or len(set(paths)) != len(paths):
            raise ValueError(f"Place {key} needs >= {images_per_place} distinct views")
        for value in paths:
            image_path = Path(value)
            if not image_path.is_absolute() or not image_path.is_file():
                raise ValueError(f"Missing/relative image path: {value}")
            canonical = str(image_path.resolve()).casefold()
            if canonical in seen_images:
                raise ValueError(f"Image appears in multiple places: {value}")
            seen_images.add(canonical)
    return places


class PlaceViews(Dataset):
    def __init__(self, places, transform):
        self.places, self.transform = places, transform

    def __len__(self):
        return len(self.places)

    def __getitem__(self, item):
        place_index, view_index, aug_seed = item
        path = self.places[place_index]["images"][view_index]
        with Image.open(path) as image:
            tensor = self.transform(image.convert("RGB"), aug_seed)
        return tensor, place_index


class PlaceBatchSampler(Sampler):
    """A shuffled complete-place pass with distinct views, dropping <P tail.

    Ordering is recomputed from epoch and seed, so resume at a batch boundary is
    exact and independent of augmentation/model randomness. Global place
    shuffling is a documented adaptation from upstream in-city shuffling.
    """
    def __init__(self, places, places_per_batch, images_per_place, seed, epoch=0, start_batch=0, steps_per_epoch=None):
        self.places, self.p, self.k, self.seed = places, places_per_batch, images_per_place, seed
        self.epoch, self.start_batch = epoch, start_batch
        if self.p < 2 or self.k < 2:
            raise ValueError("Metric learning needs P >= 2 and K >= 2")
        natural_steps = len(places) // self.p
        self.steps = natural_steps if steps_per_epoch is None else steps_per_epoch
        if not 1 <= self.steps <= natural_steps:
            raise ValueError(f"steps_per_epoch must lie in [1, {natural_steps}]")
        if not 0 <= start_batch <= self.steps:
            raise ValueError("Resume batch is outside epoch")

    def __len__(self):
        return self.steps - self.start_batch

    def __iter__(self):
        generator = torch.Generator().manual_seed(stable_seed(self.seed, self.epoch, "places"))
        order = torch.randperm(len(self.places), generator=generator).tolist()
        for batch_index in range(self.start_batch, self.steps):
            batch = []
            for place_index in order[batch_index * self.p:(batch_index + 1) * self.p]:
                view_rng = torch.Generator().manual_seed(stable_seed(self.seed, self.epoch, place_index, "views"))
                views = torch.randperm(len(self.places[place_index]["images"]), generator=view_rng)[:self.k].tolist()
                for view_index in views:
                    aug_seed = stable_seed(self.seed, self.epoch, place_index, view_index, "augmentation")
                    batch.append((place_index, view_index, aug_seed))
            yield batch
