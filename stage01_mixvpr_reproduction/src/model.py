"""Use the original backbone and aggregator, without importing Lightning.

The upstream model files remain unchanged in upstream/MixVPR. This adapter
only replaces the training-framework container with torch.nn.Module.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms as T

STAGE = Path(__file__).resolve().parents[1]


def import_file(name: str, path: Path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing upstream source: {path}. Run setup.ps1 first.")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class MixVPR4096(nn.Module):
    def __init__(self, upstream: Path | None = None):
        super().__init__()
        root = upstream or STAGE / "upstream" / "MixVPR"
        backbone = import_file("upstream_mixvpr_resnet", root / "models/backbones/resnet.py")
        aggregator = import_file("upstream_mixvpr_aggregator", root / "models/aggregators/mixvpr.py")
        # The complete official checkpoint supplies the pretrained parameters.
        self.backbone = backbone.ResNet("resnet50", pretrained=False, layers_to_crop=[4])
        self.aggregator = aggregator.MixVPR(
            in_channels=1024, in_h=20, in_w=20, out_channels=1024,
            mix_depth=4, mlp_ratio=1, out_rows=4,
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.aggregator(self.backbone(images))


def load_model(checkpoint: Path, device: str) -> MixVPR4096:
    model = MixVPR4096()
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    # Strict loading is essential: no silently random/unloaded parameters.
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def image_transform(interpolation: str = "bilinear"):
    modes = {"bilinear": T.InterpolationMode.BILINEAR, "bicubic": T.InterpolationMode.BICUBIC}
    return T.Compose([
        T.Resize((320, 320), interpolation=modes[interpolation], antialias=True),
        T.ToTensor(),
        T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
