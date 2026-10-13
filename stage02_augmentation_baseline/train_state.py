"""Checkpoint integrity, RNG recovery and explicit frozen-backbone policy."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_digest(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def rng_state():
    np_state = np.random.get_state()
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
        "python": random.getstate(),
        "numpy": [np_state[0], np_state[1].tolist(), np_state[2], np_state[3], np_state[4]],
    }


def restore_rng(state):
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"]:
        torch.cuda.set_rng_state_all([x.cpu() for x in state["cuda"]])
    random.setstate(state["python"])
    name, array, index, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(array, dtype=np.uint32), index, has_gauss, cached))


def frozen_modules(model):
    backbone = model.backbone.model
    return [backbone.conv1, backbone.bn1, backbone.layer1, backbone.layer2]


def freeze_early_backbone(model):
    for module in frozen_modules(model):
        module.requires_grad_(False)
        module.eval()


def train_mode(model):
    model.train()
    # Upstream freezes early parameters but leaves BatchNorm running statistics
    # trainable. Freeze those too for a stable small-batch fine-tuning baseline;
    # this policy is identical in both arms and recorded in run_config.json.
    for module in frozen_modules(model):
        module.eval()


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def make_checkpoint(model, optimizer, scaler, config, progress):
    return {
        "format_version": 1,
        "state_dict": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scaler": scaler.state_dict(),
        "config": config,
        "config_sha256": config_digest(config),
        "progress": progress,
        "rng_state": rng_state(),
    }


def restore_checkpoint(path, model, optimizer, scaler, config):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    expected = config_digest(config)
    if checkpoint.get("config_sha256") != expected or config_digest(checkpoint["config"]) != expected:
        raise ValueError("Resume configuration differs or checkpoint config is corrupted; use the original arguments")
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    scaler.load_state_dict(checkpoint["scaler"])
    restore_rng(checkpoint["rng_state"])
    return checkpoint["progress"]
