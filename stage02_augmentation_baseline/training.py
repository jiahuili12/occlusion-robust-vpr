"""Controlled continued training of official MixVPR on a fixed GSV manifest.

This is a small-batch fine-tuning comparison, not the original 80-epoch recipe.
Use fixed endpoints; SPEDTEST is never used to choose checkpoints or parameters.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import random
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch
from torch.utils.data import DataLoader
import torchvision
import pytorch_metric_learning
from pytorch_metric_learning import distances, losses, miners

STAGE = Path(__file__).resolve().parent
STAGE1 = STAGE.parent / "stage01_mixvpr_reproduction"
sys.path.insert(0, str(STAGE1))
from src.model import load_model
from train_data import MatchedAugmentation, PlaceBatchSampler, PlaceViews, read_places
from train_state import (atomic_save, config_digest, freeze_early_backbone, make_checkpoint, restore_checkpoint,
                         sha256, train_mode)

OFFICIAL_SHA256 = "97528606773e9920e93ca4d211daeabf1c7312480f38b45379ee5551a1b4dd24"


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--variant", choices=["original", "extra"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=STAGE1 / "weights/mixvpr_resnet50_4096.ckpt")
    parser.add_argument("--augmentation-config", type=Path, default=STAGE / "configs/augmentation.json")
    parser.add_argument("--seed", type=int, default=190223)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--places-per-batch", type=int, default=4)
    parser.add_argument("--images-per-place", type=int, default=4)
    parser.add_argument("--lr", type=float, default=0.0003)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--steps-per-epoch", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None, help="Smoke-test only; not a research result")
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--log-every", type=int, default=10)
    return parser.parse_args()


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def run(args):
    if args.epochs < 1 or args.lr <= 0 or args.warmup_steps < 0:
        raise ValueError("Invalid training budget or learning rate")
    if args.max_steps is not None and args.max_steps < 1:
        raise ValueError("max_steps must be positive")
    if args.save_every < 1 or args.log_every < 1 or args.workers < 0:
        raise ValueError("Invalid logging/worker setting")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; select the project interpreter or explicitly pass --device cpu")
    if sha256(args.checkpoint) != OFFICIAL_SHA256:
        raise ValueError("Both arms must start from the verified official checkpoint")
    if args.output.exists() and any(args.output.iterdir()) and args.resume is None:
        raise FileExistsError("Output directory is nonempty. Resume explicitly or choose a new output.")

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    places = read_places(args.manifest, args.images_per_place)
    augmentation = json.loads(args.augmentation_config.read_text(encoding="utf-8-sig"))
    if augmentation["image_size"] != [320, 320]:
        raise ValueError("Official MixVPR shape requires 320x320")
    template = PlaceBatchSampler(places, args.places_per_batch, args.images_per_place, args.seed,
                                steps_per_epoch=args.steps_per_epoch)
    budget = args.epochs * template.steps
    if args.max_steps is not None:
        budget = min(budget, args.max_steps)
    config = {
        "run_kind": "smoke_test" if args.max_steps is not None else "controlled_fine_tuning",
        "variant": args.variant, "seed": args.seed, "epochs": args.epochs,
        "places_per_batch": args.places_per_batch, "images_per_place": args.images_per_place,
        "steps_per_epoch": template.steps, "target_steps": budget,
        "manifest": str(args.manifest.resolve()), "manifest_sha256": sha256(args.manifest),
        "num_places": len(places), "num_images": sum(len(x["images"]) for x in places),
        "initial_checkpoint_sha256": OFFICIAL_SHA256, "augmentation": augmentation,
        "optimizer": {"name": "SGD", "lr": args.lr, "momentum": 0.9, "weight_decay": 0.001},
        "schedule": {"kind": "linear_warmup_then_constant", "warmup_steps": args.warmup_steps},
        "loss": {"name": "MultiSimilarityLoss", "alpha": 1, "beta": 50, "base": 0,
                 "distance": "DotProductSimilarity"},
        "miner": {"name": "MultiSimilarityMiner", "epsilon": 0.1, "distance": "CosineSimilarity"},
        "freeze": "stem, layer1, layer2 parameters and BatchNorm running stats",
        "sampler": "global distinct-place shuffle; K distinct views; drop incomplete P-place tail",
        "checkpoint_selection": "fixed training endpoint; no test-set selection",
        "precision": "fp16_autocast_forward_float32_metric_loss" if args.device == "cuda" else "float32",
        "amp_initial_scale": 1024.,
        "gradient_clipping": None, "device": args.device, "workers": args.workers,
        "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                     "torchvision": str(torchvision.__version__), "pytorch_metric_learning": pytorch_metric_learning.__version__},
        "code_sha256": {name: sha256(STAGE / name) for name in ["training.py", "train_data.py", "train_state.py"]},
        "model_source_sha256": {name: sha256(STAGE1 / name) for name in [
            "src/model.py", "upstream/MixVPR/models/backbones/resnet.py", "upstream/MixVPR/models/aggregators/mixvpr.py"]},
    }
    args.output.mkdir(parents=True, exist_ok=True)
    model = load_model(args.checkpoint, args.device)
    freeze_early_backbone(model)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=args.lr,
                                momentum=0.9, weight_decay=0.001)
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda", init_scale=1024.)
    criterion = losses.MultiSimilarityLoss(alpha=1, beta=50, base=0, distance=distances.DotProductSimilarity())
    miner = miners.MultiSimilarityMiner(epsilon=0.1, distance=distances.CosineSimilarity())
    progress = {"global_step": 0, "next_epoch": 0, "next_batch": 0, "elapsed_seconds": 0.,
                "zero_mined_steps": 0, "loss_sum": 0., "completed": False}
    if args.resume:
        progress = restore_checkpoint(args.resume, model, optimizer, scaler, config)
        log_path = args.output / "training.jsonl"
        if log_path.is_file():
            kept = []
            for line in log_path.read_text(encoding="utf-8").splitlines():
                if line.strip() and json.loads(line)["step"] <= progress["global_step"]:
                    kept.append(line)
            log_path.write_text("\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
    write_json(args.output / "run_config.json", config)
    write_json(args.output / "status.json", {**progress, "status": "running"})
    data = PlaceViews(places, MatchedAugmentation(args.variant, augmentation))
    start, prior_elapsed = time.perf_counter(), progress["elapsed_seconds"]
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    def save(status):
        progress["elapsed_seconds"] = prior_elapsed + time.perf_counter() - start
        atomic_save(make_checkpoint(model, optimizer, scaler, config, progress), args.output / "last.ckpt")
        write_json(args.output / "status.json", {**progress, "status": status, "updated_utc": datetime.now(timezone.utc).isoformat()})
        write_json(args.output / "training_summary.json", {
            "completed": progress["completed"], "target_steps": budget, "actual_steps": progress["global_step"],
            "config_sha256": config_digest(config),
            "last_checkpoint": str((args.output / "last.ckpt").resolve()),
            "seed": args.seed, "variant": args.variant, "manifest_sha256": config["manifest_sha256"],
            "run_kind": config["run_kind"], "zero_mined_steps": progress["zero_mined_steps"],
            "elapsed_seconds": progress["elapsed_seconds"], "status": status,
        })

    try:
        if args.resume is None:
            # A first-step CUDA OOM or early interruption must still leave a
            # valid recovery point; never require discarding an existing run.
            save("running")
        for epoch in range(progress["next_epoch"], args.epochs):
            if progress["global_step"] >= budget:
                break
            start_batch = progress["next_batch"] if epoch == progress["next_epoch"] else 0
            sampler = PlaceBatchSampler(places, args.places_per_batch, args.images_per_place, args.seed, epoch,
                                        start_batch, args.steps_per_epoch)
            # Isolate DataLoader iterator's seed draw from model dropout and RNG recovery.
            loader_rng = torch.Generator().manual_seed(args.seed + epoch)
            loader = DataLoader(data, batch_sampler=sampler, num_workers=args.workers,
                                pin_memory=args.device == "cuda", generator=loader_rng)
            train_mode(model)
            for batch_index, (images, labels) in enumerate(loader, start=start_batch):
                if progress["global_step"] >= budget:
                    break
                step_start = time.perf_counter()
                lr_scale = min(1., (progress["global_step"] + 1) / max(1, args.warmup_steps))
                for group in optimizer.param_groups:
                    group["lr"] = args.lr * lr_scale
                images, labels = images.to(args.device, non_blocking=True), labels.to(args.device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=args.device, dtype=torch.float16, enabled=args.device == "cuda"):
                    descriptors = model(images)
                descriptors = descriptors.float()
                pairs = miner(descriptors, labels)
                loss = criterion(descriptors, labels, pairs)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at step {progress['global_step']}")
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                finite_gradients = [torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None]
                if not bool(torch.stack(finite_gradients).all()):
                    raise FloatingPointError(f"Non-finite gradients at step {progress['global_step']}; resume prior checkpoint")
                scaler.step(optimizer)
                scaler.update()
                value = float(loss.detach())
                positive_pairs, negative_pairs = len(pairs[0]), len(pairs[2])
                progress["global_step"] += 1
                progress["loss_sum"] += value
                progress["zero_mined_steps"] += int(positive_pairs == 0 or negative_pairs == 0)
                progress["next_epoch"] = epoch + 1 if batch_index + 1 == template.steps else epoch
                progress["next_batch"] = 0 if batch_index + 1 == template.steps else batch_index + 1
                record = {"step": progress["global_step"], "epoch": epoch + 1, "batch": batch_index + 1,
                          "loss": value, "lr": optimizer.param_groups[0]["lr"],
                          "mined_positive_pairs": positive_pairs, "mined_negative_pairs": negative_pairs,
                          "mined_anchor_fraction": len(set(pairs[0].tolist())) / len(labels),
                          "step_seconds": time.perf_counter() - step_start,
                          "elapsed_seconds": prior_elapsed + time.perf_counter() - start,
                          "peak_cuda_gb": torch.cuda.max_memory_allocated() / 1024**3 if args.device == "cuda" else 0.}
                with (args.output / "training.jsonl").open("a", encoding="utf-8") as log:
                    log.write(json.dumps(record) + "\n")
                if record["step"] == 1 or record["step"] % args.log_every == 0:
                    print(json.dumps(record), flush=True)
                if record["step"] % args.save_every == 0:
                    save("running")
            save("running")
        progress["completed"] = progress["global_step"] == budget
        progress["mean_training_loss"] = progress["loss_sum"] / max(1, progress["global_step"])
        save("completed")
        print(json.dumps({"status": "completed", "variant": args.variant, "seed": args.seed, **progress}), flush=True)
    except BaseException as error:
        # Keep the last valid checkpoint; a half-finished optimizer update must
        # not be saved as a resumable batch boundary.
        write_json(args.output / "failure.json", {"type": type(error).__name__, "message": str(error),
                                                   "last_completed_step": progress["global_step"]})
        raise


if __name__ == "__main__":
    run(arguments())
