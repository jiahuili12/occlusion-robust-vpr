"""Evaluate checkpoints only on the frozen GSV chronological development split."""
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
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from prepare_dev import DATASET, STAGE, PROJECT, sha256, validate_protocol, write_json

STAGE1 = PROJECT / "stage01_mixvpr_reproduction"
STAGE2 = PROJECT / "stage02_augmentation_baseline"
sys.path.insert(0, str(STAGE2))
sys.path.insert(0, str(STAGE1))
from corruption import CONDITIONS, corruption_parameters, transform_query
from src.metrics import recall_at_k, retrieve
from src.model import load_model

OFFICIAL_SHA256 = "97528606773e9920e93ca4d211daeabf1c7312480f38b45379ee5551a1b4dd24"


def validate_checkpoint_metadata(payload, checkpoint_hash, name, training_seed=None):
    if name == "official":
        if checkpoint_hash != OFFICIAL_SHA256 or training_seed is not None:
            raise ValueError("Official development evaluation requires the verified fixed checkpoint and no training seed")
        return None
    config, progress = payload.get("config", {}), payload.get("progress", {})
    expected = {"augmented_ft": "controlled_fine_tuning", "distilled_ft": "controlled_distillation"}
    if name not in expected or config.get("run_kind") != expected[name] or config.get("variant") != "extra":
        raise ValueError("Checkpoint does not match the requested development arm")
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if payload.get("config_sha256") != digest:
        raise ValueError("Training configuration hash mismatch")
    if progress.get("completed") is not True or progress.get("global_step") != config.get("target_steps"):
        raise ValueError("Only completed prespecified training endpoints may be evaluated")
    if config.get("initial_checkpoint_sha256") != OFFICIAL_SHA256:
        raise ValueError("Checkpoint did not start from the common official initialization")
    if training_seed is not None and training_seed != config.get("seed"):
        raise ValueError("Requested training seed differs from saved checkpoint")
    if name == "distilled_ft":
        if not isinstance(config.get("lambda_distill"), (int, float)) or config["lambda_distill"] < 0:
            raise ValueError("Invalid distillation weight")
        if config.get("teacher", {}).get("checkpoint_sha256") != OFFICIAL_SHA256:
            raise ValueError("Teacher is not the prespecified official checkpoint")
    return config


class ProtocolImages(Dataset):
    def __init__(self, records, condition, seed):
        self.records, self.condition, self.seed = records, condition, seed

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        record = self.records[index]
        with Image.open(record["path"]) as image:
            tensor = transform_query(image, record["member"], self.condition, self.seed)
        return tensor, index


def extract(model, dataset, args, label):
    result = np.empty((len(dataset), 4096), np.float32)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.workers, pin_memory=args.device == "cuda")
    with torch.inference_mode():
        for images, indices in tqdm(loader, desc=label, mininterval=2):
            result[indices.numpy()] = model(images.to(args.device, non_blocking=True)).cpu().numpy()
    if not np.isfinite(result).all() or not np.allclose(np.linalg.norm(result, axis=1), 1, atol=1e-4):
        raise RuntimeError("Nonfinite or unnormalized descriptors")
    return result


def source_fingerprints():
    paths = [Path(__file__), STAGE / "prepare_dev.py", STAGE2 / "corruption.py",
             STAGE1 / "src/model.py", STAGE1 / "src/metrics.py",
             STAGE1 / "upstream/MixVPR/models/backbones/resnet.py",
             STAGE1 / "upstream/MixVPR/models/aggregators/mixvpr.py"]
    return {str(path.resolve()): sha256(path) for path in paths}


def cache_is_valid(output, signature):
    output = Path(output)
    try:
        result = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
        if result.get("cache_signature") != signature or result.get("completed") is not True:
            return False
        if result.get("evaluation_manifest_sha256") != sha256(output / "evaluation_manifest.json"):
            return False
        if result.get("predictions_sha256") != sha256(output / "predictions.csv"):
            return False
        if set(result["recall_percent"]) != set(CONDITIONS):
            return False
        if result["reference_count"] != signature["reference_count"] or result["query_count"] != signature["query_count"]:
            return False
        with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
            records = list(csv.DictReader(stream))
        if len(records) != result["query_count"] * len(CONDITIONS):
            return False
        for condition in CONDITIONS:
            rows = [r for r in records if r["condition"] == condition]
            if sorted(int(r["query_index"]) for r in rows) != list(range(result["query_count"])):
                return False
            for k in (1, 5, 10):
                recomputed = sum(int(r[f"hit_at_{k}"]) for r in rows) / len(rows) * 100
                if abs(recomputed - result["recall_percent"][condition][f"R@{k}"]) > 1e-9:
                    return False
        primary = float(np.mean([result["recall_percent"][c]["R@1"] for c in CONDITIONS if c != "clean"]))
        return abs(primary - result["primary_dev_score"]) < 1e-9
    except (OSError, ValueError, KeyError, TypeError, ZeroDivisionError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=STAGE / "data/dev_protocol.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--name", choices=["official", "augmented_ft", "distilled_ft"], required=True)
    parser.add_argument("--training-seed", type=int)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("Batch size must be positive and workers nonnegative")
    args.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")
    torch.set_num_threads(8)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    protocol = json.loads(args.protocol.read_text(encoding="utf-8-sig"))
    validate_protocol(protocol, check_images=True)
    if len(protocol["references"]) < 10:
        raise ValueError("Recall@10 requires at least ten gallery references")
    checkpoint_hash = sha256(args.checkpoint)
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    training_config = validate_checkpoint_metadata(payload, checkpoint_hash, args.name, args.training_seed)
    del payload
    if training_config:
        args.training_seed = training_config["seed"]
        if training_config.get("manifest_sha256") and training_config["manifest_sha256"] != protocol["source_train_manifest_sha256"]:
            raise ValueError("Checkpoint training source differs from the protocol's excluded training split")
    signature = {
        "checkpoint_sha256": checkpoint_hash, "name": args.name, "training_seed": args.training_seed,
        "protocol_sha256": sha256(args.protocol), "corruption_seed": args.seed, "conditions": CONDITIONS,
        "source_sha256": source_fingerprints(), "device": args.device,
        "batch_size": args.batch_size, "workers": args.workers,
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "reference_count": protocol["reference_count"], "query_count": protocol["query_count"],
    }
    if not args.force and cache_is_valid(args.output, signature):
        print(f"Verified completed development evaluation: {args.output / 'metrics.json'}", flush=True)
        return
    args.output.mkdir(parents=True, exist_ok=True)
    # Remove only the completion marker; partial outputs will be regenerated below.
    (args.output / "metrics.json").unlink(missing_ok=True)
    manifest = {
        "dataset": DATASET, "protocol_sha256": signature["protocol_sha256"],
        "references": protocol["references"], "queries": protocol["queries"], "positives": protocol["positives"],
        "corruption_seed": args.seed, "gallery_corrupted": False,
        "reference_transform": "clean_bilinear_320_ImageNet_normalization",
        "conditions": {condition: [corruption_parameters(q["member"], condition, args.seed)
                                   for q in protocol["queries"]] for condition in CONDITIONS},
    }
    write_json(args.output / "evaluation_manifest.json", manifest)
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "name": args.name, "dataset": DATASET,
        "training_seed": args.training_seed, "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash, "training_config": training_config,
        "protocol": protocol["protocol"], "protocol_sha256": signature["protocol_sha256"],
        "reference_count": protocol["reference_count"], "query_count": protocol["query_count"],
        "corruption_seed": args.seed, "conditions": CONDITIONS, "cache_signature": signature,
        "source_sha256": signature["source_sha256"],
        "evaluation_manifest_sha256": sha256(args.output / "evaluation_manifest.json"),
        "precision": "float32", "interpolation": "bilinear", "input_size": [320, 320],
        "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version(),
        "batch_size": args.batch_size, "workers": args.workers, "gallery_corrupted": False,
        "recall_percent": {}, "correct_query_counts": {}, "limitations": protocol["limitations"],
    }
    model = load_model(args.checkpoint, args.device)
    start = time.perf_counter()
    reference = extract(model, ProtocolImages(protocol["references"], "clean", args.seed), args, "Dev gallery")
    with (args.output / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "query_index", "query_path", "hit_at_1", "hit_at_5", "hit_at_10",
                         "positive_reference_indices", "top10_reference_indices", "top10_squared_l2"])
        for condition in CONDITIONS:
            query = extract(model, ProtocolImages(protocol["queries"], condition, args.seed), args, condition)
            predictions, distances = retrieve(query, reference, top_k=10, device=args.device)
            metrics, hits = recall_at_k(predictions, protocol["positives"])
            result["recall_percent"][condition] = metrics
            result["correct_query_counts"][condition] = {f"R@{k}": int(value.sum()) for k, value in hits.items()}
            for i, record in enumerate(protocol["queries"]):
                writer.writerow([condition, i, record["member"], int(hits[1][i]), int(hits[5][i]), int(hits[10][i]),
                                 json.dumps(protocol["positives"][i]), json.dumps(predictions[i].tolist()),
                                 json.dumps(distances[i].tolist())])
            stream.flush()
            print(condition, json.dumps(metrics), flush=True)
    clean = result["recall_percent"]["clean"]
    result["drop_from_clean_pp"] = {
        condition: {metric: clean[metric] - value for metric, value in values.items()}
        for condition, values in result["recall_percent"].items()}
    result["macro_corrupted_recall_percent"] = {
        metric: float(np.mean([result["recall_percent"][c][metric] for c in CONDITIONS if c != "clean"]))
        for metric in clean}
    result["primary_dev_score"] = result["macro_corrupted_recall_percent"]["R@1"]
    result["macro_note"] = "Equal-weight mean of nine prespecified corruption conditions; a tuning score, not final-test performance."
    result["predictions_sha256"] = sha256(args.output / "predictions.csv")
    result["total_seconds"] = time.perf_counter() - start
    result["completed"] = True
    write_json(args.output / "metrics.json", result)
    print(f"Development macro R@1: {result['primary_dev_score']:.4f}; results: {args.output / 'metrics.json'}", flush=True)


if __name__ == "__main__":
    main()
