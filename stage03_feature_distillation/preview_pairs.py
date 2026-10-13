"""CPU-only fixed examples of the exact teacher/student training views."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
import torch
from torchvision.transforms import functional as F
from torchvision.transforms import InterpolationMode

from paired_data import PairedAugmentation, stable_seed

STAGE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VPR_PROJECT_ROOT", STAGE.parent))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_image(tensor, config):
    mean = tensor.new_tensor(config["normalization"]["mean"])[:, None, None]
    std = tensor.new_tensor(config["normalization"]["std"])[:, None, None]
    return F.to_pil_image((tensor * std + mean).clamp(0, 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=PROJECT / "stage02_augmentation_baseline/data/gsv_subset/train_manifest.json")
    parser.add_argument("--augmentation-config", type=Path, default=PROJECT / "stage02_augmentation_baseline/configs/augmentation.json")
    parser.add_argument("--seed", type=int, default=190223)
    parser.add_argument("--output", type=Path, default=STAGE / "outputs/pair_preview.png")
    args = parser.parse_args()
    torch.set_num_threads(4)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    config = json.loads(args.augmentation_config.read_text(encoding="utf-8-sig"))
    places = manifest["places"][:3]
    if len(places) < 3:
        raise ValueError("Preview requires the first three training places")
    transform = PairedAugmentation(config)
    canvas = Image.new("RGB", (1056, 1180), "#f3f5f8")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=18)
    heading = ImageFont.load_default(size=23)
    draw.text((24, 15), "Stage 3: paired training inputs (fixed examples)", font=heading, fill="#111827")
    draw.text((24, 51), "Teacher sees shared base RandAugment; student receives the same view + extra corruption.", font=font, fill="#374151")
    titles = ["Original (resized)", "Teacher: shared base view", "Student: base + extra"]
    for col, title in enumerate(titles):
        draw.text((24 + col*344, 91), title, font=font, fill="#111827")
    records = []
    for row, place in enumerate(places):
        image_path = Path(place["images"][0])
        aug_seed = stable_seed(args.seed, 0, row, 0, "augmentation")
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            original = F.resize(image, [320, 320], interpolation=InterpolationMode.BILINEAR, antialias=True)
            student, teacher = transform(image, aug_seed)
        for col, view in enumerate((original, tensor_image(teacher, config), tensor_image(student, config))):
            canvas.paste(view, (24 + col*344, 125 + row*346))
        label = f"{place['place_key']} | first view | fixed epoch 0 seed"
        draw.text((24, 449 + row*346), label, font=font, fill="#374151")
        records.append({"place_index": row, "place_key": place["place_key"], "view_index": 0,
                        "image": str(image_path.resolve()), "image_sha256": sha256(image_path),
                        "augmentation_seed": aug_seed,
                        "base_rng_seed": stable_seed(aug_seed, "base"), "extra_rng_seed": stable_seed(aug_seed, "extra"),
                        "teacher_student_mean_abs_normalized_difference": float((teacher-student).abs().mean()),
                        "teacher_student_exactly_equal": bool(torch.equal(teacher, student)),
                        "teacher_tensor_sha256": hashlib.sha256(teacher.numpy().tobytes()).hexdigest(),
                        "student_tensor_sha256": hashlib.sha256(student.numpy().tobytes()).hexdigest()})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.output)
    metadata = {
        "selection": "First three places in the frozen training manifest, first image of each; no search for visually impressive examples.",
        "seed": args.seed, "epoch": 0, "device": "cpu", "augmentation": config,
        "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
        "augmentation_config_sha256": sha256(args.augmentation_config),
        "preview_sha256": sha256(args.output), "records": records,
        "teacher_is_pristine": False,
        "note": "Base RandAugment may change geometry and appearance. Relatively clean means before the additional student-only corruption; random extra transforms may sometimes leave a sample unchanged.",
        "source_sha256": {str(path.resolve()): sha256(path) for path in [Path(__file__), STAGE / "paired_data.py", PROJECT / "stage02_augmentation_baseline/train_data.py"]},
    }
    args.output.with_suffix(".json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"preview": str(args.output.resolve()), "records": records}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
