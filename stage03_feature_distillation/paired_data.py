"""Paired views with exactly the Stage 2 student's augmentation and RNG stream.

The teacher's view is relatively clean: the shared Resize/RandAugment image
before the additional brightness, blur and erasing. It is not pristine because
the baseline RandAugment itself can alter appearance or geometry.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

from PIL import Image
from torch.utils.data import Dataset

ROOT = Path(os.environ.get("VPR_PROJECT_ROOT", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(ROOT / "stage02_augmentation_baseline"))
from train_data import MatchedAugmentation, isolated_cpu_rng, stable_seed


class PairedAugmentation(MatchedAugmentation):
    def __init__(self, config):
        super().__init__("extra", config)

    def __call__(self, image, seed):
        base = self.base_image(image, seed)
        # Deterministic tensor conversion/normalization consumes no RNG. The
        # original shared PIL view remains unchanged by extra transforms.
        teacher = self.normalize(self.to_tensor(base))
        with isolated_cpu_rng(stable_seed(seed, "extra")):
            student = self.extra_pil(base)
            student = self.to_tensor(student)
            student = self.extra_tensor(student)
        return self.normalize(student), teacher


class PairedPlaceViews(Dataset):
    def __init__(self, places, transform):
        self.places, self.transform = places, transform

    def __len__(self):
        return len(self.places)

    def __getitem__(self, item):
        place_index, view_index, aug_seed = item
        with Image.open(self.places[place_index]["images"][view_index]) as image:
            student, teacher = self.transform(image.convert("RGB"), aug_seed)
        return student, teacher, place_index
