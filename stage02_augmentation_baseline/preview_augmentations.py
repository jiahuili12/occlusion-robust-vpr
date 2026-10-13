"""Visualize candidate disturbances without training on the SPEDTEST examples."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torchvision
from PIL import Image, ImageDraw, ImageFont
from torchvision import transforms as T
from torchvision.transforms import functional as F

from augmentations import build_train_transform, load_config, DEFAULT_CONFIG

STAGE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="Optional single image for illustration")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--output", type=Path, default=STAGE / "outputs/augmentation_preview")
    args = parser.parse_args()
    config = load_config(args.config)
    torch.manual_seed(args.seed)
    torch.set_num_threads(4)
    if args.image:
        paths = [args.image.resolve()]
    else:
        query_root = STAGE.parent / "stage01_mixvpr_reproduction/data/SPEDTEST/query"
        paths = [query_root / f"{i:07d}.jpg" for i in (0, 100, 300, 500)]
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Preview input missing: {path}")
    args.output.mkdir(parents=True, exist_ok=True)
    font_path = Path("C:/Windows/Fonts/arial.ttf")
    font = ImageFont.truetype(str(font_path), 17) if font_path.is_file() else ImageFont.load_default()
    sheet = Image.new("RGB", (1300, 90 + 280 * len(paths)), "#f3f6fa")
    draw = ImageDraw.Draw(sheet)
    draw.text((15, 12), "Stage 02 | Augmentation preview only - no training or performance result", fill="#122337", font=font)
    draw.text((15, 38), "SPEDTEST images are used only to illustrate transforms; originals are unchanged.", fill="#475569", font=font)
    size = tuple(config["image_size"])
    training_transform = build_train_transform("extra", config)
    normalization = config["normalization"]
    mean = torch.tensor(normalization["mean"]).view(3, 1, 1)
    std = torch.tensor(normalization["std"]).view(3, 1, 1)
    manifest = []
    for row, path in enumerate(paths):
        with Image.open(path) as source:
            rgb = source.convert("RGB")
        clean = F.resize(rgb, size, interpolation=T.InterpolationMode.BILINEAR, antialias=True)
        tensor = F.to_tensor(clean)
        occlusion = config["extra_occlusion"]
        occluded = T.RandomErasing(p=1, scale=tuple(occlusion["area_fraction"]),
                                  ratio=tuple(occlusion["aspect_ratio"]), value=occlusion["fill"])(tensor)
        factor = config["extra_brightness"]["factor"][row % 2]
        transformed = training_transform(rgb)
        recovered = transformed * std + mean
        if not torch.isfinite(recovered).all() or recovered.min() < -1e-6 or recovered.max() > 1.000001:
            raise RuntimeError("Invalid transform output")
        views = [
            ("Original (resized)", clean),
            ("Occlusion (forced example)", F.to_pil_image(occluded)),
            ("Blur (sigma=2.0 example)", F.gaussian_blur(clean, 11, [2.0, 2.0])),
            (f"Brightness x{factor:.1f}", F.adjust_brightness(clean, factor)),
            ("Sample from training policy", F.to_pil_image(recovered.clamp(0, 1))),
        ]
        for col, (label, image) in enumerate(views):
            x, y = 10 + col * 260, 82 + row * 280
            draw.text((x, y), label, fill="#152438", font=font)
            sheet.paste(image.resize((246, 246)), (x, y + 25))
        manifest.append({"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "brightness_example_factor": factor})
    sheet.save(args.output / "preview.jpg", quality=94)
    record = {
        "purpose": "visualization_only_no_training_no_evaluation",
        "seed": args.seed, "torch": torch.__version__, "torchvision": torchvision.__version__,
        "config": config, "source_images": manifest,
        "note": "Single-corruption columns force an example. The last column samples the actual candidate stochastic training policy, including original RandAugment. Parameters are not tuned on SPEDTEST.",
    }
    (args.output / "manifest.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    print(f"Preview: {args.output / 'preview.jpg'}")
    print("Visualization complete. No model was trained; no benchmark metrics were computed.")


if __name__ == "__main__":
    main()
