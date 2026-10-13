"""Stage 3 SPED evaluation: same frozen protocol as Stage 2, after dev selection.

Adapted from stage02/evaluate_robustness.py; only checkpoint validation and
selection gating differ. Corruptions, gallery, preprocessing and retrieval are
reused unchanged. No teacher is required at inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

STAGE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VPR_PROJECT_ROOT", STAGE.parent)).resolve()
STAGE2 = PROJECT / "stage02_augmentation_baseline"
sys.path.insert(0, str(STAGE2))
from corruption import CONDITIONS, corruption_parameters, transform_query, preview_image
OFFICIAL_SHA256 = "97528606773e9920e93ca4d211daeabf1c7312480f38b45379ee5551a1b4dd24"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def validate_checkpoint_metadata(payload, checkpoint_hash, name, training_seed=None):
    if name == "official":
        if checkpoint_hash != OFFICIAL_SHA256:
            raise ValueError("The official arm must use the verified original checkpoint")
        if training_seed is not None:
            raise ValueError("The fixed official checkpoint has no new training seed")
        return None
    config, progress = payload.get("config", {}), payload.get("progress", {})
    variant = {"original_ft": "original", "augmented_ft": "extra", "distilled_ft": "extra"}.get(name)
    if variant is None or config.get("variant") != variant:
        raise ValueError("Arm name does not match the saved training variant")
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if payload.get("config_sha256") != digest:
        raise ValueError("Training configuration hash mismatch")
    expected_kind = "controlled_distillation" if name == "distilled_ft" else "controlled_fine_tuning"
    if config.get("run_kind") != expected_kind:
        raise ValueError("Smoke tests cannot be reported as the research comparison")
    if progress.get("completed") is not True or progress.get("global_step") != config.get("target_steps"):
        raise ValueError("Only the prespecified completed training endpoint may be evaluated as the main result")
    if config.get("initial_checkpoint_sha256") != OFFICIAL_SHA256:
        raise ValueError("Fine-tuned checkpoint did not start from the common official anchor")
    if training_seed is not None and training_seed != config.get("seed"):
        raise ValueError("Requested training seed differs from checkpoint")
    if name == "distilled_ft":
        if config.get("lambda_distill", 0) <= 0:
            raise ValueError("The distilled arm requires a positive distillation weight")
        if config.get("teacher", {}).get("checkpoint_sha256") != OFFICIAL_SHA256:
            raise ValueError("Unexpected teacher initialization")
    return config


class CorruptedImages(Dataset):
    def __init__(self, paths, root, condition, seed):
        self.paths, self.root, self.condition, self.seed = paths, root, condition, seed

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        with Image.open(path) as image:
            tensor = transform_query(image, path.relative_to(self.root).as_posix(), self.condition, self.seed)
        return tensor, index


def extract(model, dataset, args, label):
    features = np.empty((len(dataset), 4096), np.float32)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=args.device == "cuda")
    with torch.inference_mode():
        for images, indices in tqdm(loader, desc=label, mininterval=2):
            descriptors = model(images.to(args.device, non_blocking=True))
            features[indices.numpy()] = descriptors.cpu().numpy()
    if not np.isfinite(features).all() or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4):
        raise RuntimeError("Invalid or unnormalized descriptors")
    return features


def image_fingerprint(paths, root):
    records = [{"path": p.relative_to(root).as_posix(), "sha256": sha256(p)} for p in paths]
    digest = hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest()
    return records, digest


def make_preview(benchmark, seed, output):
    # Fixed query indices; visual selection does not depend on model predictions.
    sample = [0, len(benchmark.queries)//2, len(benchmark.queries)-1]
    sheet = Image.new("RGB", (len(sample)*256, len(CONDITIONS)*205), "#111827")
    draw = ImageDraw.Draw(sheet)
    for row, condition in enumerate(CONDITIONS):
        for col, index in enumerate(sample):
            path = benchmark.queries[index]
            with Image.open(path) as image:
                tensor = transform_query(image, path.relative_to(benchmark.root).as_posix(), condition, seed)
            sheet.paste(preview_image(tensor).resize((184, 184)), (col*256+36, row*205+20))
            draw.text((col*256+5, row*205+4), f"{condition} | q{index}", fill="white")
    sheet.save(output / "corruption_preview.jpg", quality=91)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1", type=Path, default=PROJECT / "stage01_mixvpr_reproduction")
    parser.add_argument("--dataset", choices=["sped", "msls"], default="sped")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", required=True, choices=["official", "original_ft", "augmented_ft", "distilled_ft"])
    parser.add_argument("--selection", type=Path, required=True, help="Locked dev-only lambda decision, written before SPED evaluation")
    parser.add_argument("--training-seed", type=int, help="Training seed if fine-tuned; not the corruption seed")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261012, help="Fixed corruption seed, identical across all arms")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--save-features", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive; workers nonnegative")
    if args.dataset == "msls" and args.data_root is None:
        parser.error("MSLS requires --data-root")
    sys.path.insert(0, str(args.stage1.resolve()))
    from src.data import ImageDataset, load_msls, load_sped, validate_official_protocol
    from src.metrics import recall_at_k, retrieve
    from src.model import image_transform, load_model

    args.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    benchmark = load_sped(args.data_root or args.stage1 / "data") if args.dataset == "sped" else load_msls(
        args.data_root, args.stage1 / "upstream/MixVPR/datasets/msls_val")
    validate_official_protocol(benchmark)
    checkpoint_hash = sha256(args.checkpoint)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    training_config = validate_checkpoint_metadata(payload, checkpoint_hash, args.name, args.training_seed)
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if not selection.get("frozen_utc") or selection.get("selection_dataset") != "GSV-Cities-continuation-dev-cross-date":
        raise ValueError("A frozen GSV-dev selection is required before SPED evaluation")
    if args.name == "distilled_ft" and training_config["lambda_distill"] != selection["selected_lambda"]:
        raise ValueError("Checkpoint does not use the dev-selected distillation weight")
    if training_config:
        args.training_seed = training_config["seed"]
    del payload
    args.output.mkdir(parents=True, exist_ok=True)
    refs, ref_hash = image_fingerprint(benchmark.references, benchmark.root)
    queries, query_hash = image_fingerprint(benchmark.queries, benchmark.root)
    manifest = {
        "dataset": benchmark.name, "corruption_seed": args.seed, "references": refs, "queries": queries,
        "positives": benchmark.positives, "reference_transform": "clean_bilinear_320_ImageNet_normalization",
        "conditions": {
            condition: [corruption_parameters(p.relative_to(benchmark.root).as_posix(), condition, args.seed)
                        for p in benchmark.queries] for condition in CONDITIONS},
    }
    write_json(args.output / "evaluation_manifest.json", manifest)
    source_files = [Path(__file__), STAGE2 / "corruption.py", args.stage1 / "src/model.py",
                    args.stage1 / "src/data.py", args.stage1 / "src/metrics.py",
                    args.stage1 / "upstream/MixVPR/models/backbones/resnet.py",
                    args.stage1 / "upstream/MixVPR/models/aggregators/mixvpr.py"]
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "name": args.name,
        "training_seed": args.training_seed, "dataset": benchmark.name,
        "reference_count": len(refs), "query_count": len(queries), "protocol": benchmark.protocol,
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "training_config": training_config,
        "selection_path": str(args.selection.resolve()), "selection_sha256": sha256(args.selection),
        "corruption_seed": args.seed, "conditions": CONDITIONS,
        "reference_image_sha256": ref_hash, "query_image_sha256": query_hash,
        "evaluation_manifest_sha256": sha256(args.output / "evaluation_manifest.json"),
        "source_sha256": {str(p.resolve()): sha256(p) for p in source_files},
        "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "precision": "float32", "interpolation": "bilinear", "input_size": [320, 320],
        "torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version(),
        "batch_size": args.batch_size, "workers": args.workers,
        "gallery_corrupted": False, "recall_percent": {}, "correct_query_counts": {},
        "limitations": ["Fixed pretrained or continued-training checkpoint; this evaluation does not train.",
                        "SPEDTEST is not an unseen-street-intersection or robot-deployment experiment.",
                        "No confidence calibration or unknown-place rejection is performed.",
                        "Synthetic corruption severities were fixed in code before arm comparison."],
    }
    model = load_model(args.checkpoint, args.device)
    start = time.perf_counter()
    # The reference gallery is never artificially corrupted, for any arm/condition.
    reference = extract(model, ImageDataset(benchmark.references, image_transform("bilinear")), args, "Clean gallery")
    if args.save_features:
        np.save(args.output / "reference_features.npy", reference, allow_pickle=False)
    with (args.output / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "query_index", "query_path", "hit_at_1", "hit_at_5", "hit_at_10",
                         "positive_reference_indices", "top10_reference_indices", "top10_squared_l2"])
        for condition in CONDITIONS:
            query = extract(model, CorruptedImages(benchmark.queries, benchmark.root, condition, args.seed), args, condition)
            predictions, distances = retrieve(query, reference, top_k=10, device=args.device)
            metrics, hits = recall_at_k(predictions, benchmark.positives)
            result["recall_percent"][condition] = metrics
            result["correct_query_counts"][condition] = {f"R@{k}": int(value.sum()) for k, value in hits.items()}
            for i, path in enumerate(benchmark.queries):
                writer.writerow([condition, i, path.relative_to(benchmark.root).as_posix(),
                                 int(hits[1][i]), int(hits[5][i]), int(hits[10][i]),
                                 json.dumps(benchmark.positives[i]), json.dumps(predictions[i].tolist()),
                                 json.dumps(distances[i].tolist())])
            stream.flush()
            if args.save_features:
                np.save(args.output / f"{condition}_features.npy", query, allow_pickle=False)
            print(condition, json.dumps(metrics), flush=True)
    clean = result["recall_percent"]["clean"]
    result["drop_from_clean_pp"] = {
        condition: {metric: clean[metric] - value for metric, value in recalls.items()}
        for condition, recalls in result["recall_percent"].items()}
    result["macro_corrupted_recall_percent"] = {
        metric: float(np.mean([recalls[metric] for condition, recalls in result["recall_percent"].items()
                               if condition != "clean"])) for metric in clean}
    result["macro_note"] = "Unweighted mean over these nine prespecified synthetic corruption conditions; not universal robustness."
    result["total_seconds"] = time.perf_counter() - start
    result["predictions_sha256"] = sha256(args.output / "predictions.csv")
    write_json(args.output / "metrics.json", result)
    make_preview(benchmark, args.seed, args.output)
    print(f"Results: {args.output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
