"""Retrieve gallery images with a deployed student only; no teacher is loaded."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset

STAGE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VPR_PROJECT_ROOT", STAGE.parent))
STAGE1 = PROJECT / "stage01_mixvpr_reproduction"
sys.path.insert(0, str(STAGE1))
from src.metrics import retrieve
from src.model import image_transform, load_model

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gallery_paths(root):
    root = Path(root).resolve()
    if not root.is_dir():
        raise ValueError(f"Gallery directory does not exist: {root}")
    paths = sorted((p.resolve() for p in root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                   key=lambda p: (p.as_posix().casefold(), p.as_posix()))
    if not paths:
        raise ValueError("Gallery contains no supported images")
    if len(set(str(p).casefold() for p in paths)) != len(paths):
        raise ValueError("Gallery contains duplicated resolved image paths")
    return paths


class RetrievalImages(Dataset):
    def __init__(self, paths):
        self.paths = paths
        self.transform = image_transform("bilinear")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            return self.transform(image.convert("RGB")), index


def descriptors(model, paths, device):
    features = np.empty((len(paths), 4096), dtype=np.float32)
    loader = DataLoader(RetrievalImages(paths), batch_size=16, shuffle=False, num_workers=0,
                        pin_memory=device == "cuda")
    with torch.inference_mode():
        for images, indices in loader:
            features[indices.numpy()] = model(images.to(device, non_blocking=True)).cpu().numpy()
    if not np.isfinite(features).all() or not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4):
        raise RuntimeError("Student returned invalid or non-unit-norm descriptors")
    return features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=STAGE / "outputs/c2c_v1/deployment/student.ckpt")
    parser.add_argument("--query", type=Path, required=True)
    parser.add_argument("--gallery-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("top-k must be positive")
    query = args.query.resolve()
    if not query.is_file():
        parser.error("query must be an existing image file")
    args.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    paths = gallery_paths(args.gallery_root)
    gallery = [{"path": str(path), "sha256": sha256(path)} for path in paths]
    checkpoint_hash = sha256(args.checkpoint)
    model = load_model(args.checkpoint, args.device)
    start = time.perf_counter()
    reference_features = descriptors(model, paths, args.device)
    query_features = descriptors(model, [query], args.device)
    indices, distances = retrieve(query_features, reference_features, top_k=args.top_k, device=args.device)
    source_paths = [Path(__file__), STAGE1 / "src/model.py", STAGE1 / "src/metrics.py",
                    STAGE1 / "upstream/MixVPR/models/backbones/resnet.py",
                    STAGE1 / "upstream/MixVPR/models/aggregators/mixvpr.py"]
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "mode": "student_only_retrieval",
        "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_hash,
        "query": {"path": str(query), "sha256": sha256(query)}, "gallery_count": len(paths),
        "gallery": gallery, "gallery_sha256": hashlib.sha256(json.dumps(gallery, sort_keys=True).encode()).hexdigest(),
        "candidates": [{"rank": rank + 1, "path": str(paths[index]), "image_sha256": gallery[index]["sha256"],
                        "gallery_index": int(index), "squared_l2_distance": float(distances[0, rank])}
                       for rank, index in enumerate(indices[0])],
        "requested_top_k": args.top_k, "returned_top_k": len(indices[0]),
        "query_file_in_gallery": str(query).casefold() in {str(p).casefold() for p in paths},
        "teacher_loaded": False, "gallery_encoded_with_same_student": True,
        "descriptor_dimension": 4096, "descriptor_normalization": "L2 unit norm",
        "preprocessing": "RGB; bilinear 320x320; ImageNet normalization; no artificial corruption",
        "device": args.device, "precision": "float32", "batch_size": 16,
        "torch": torch.__version__, "retrieval_seconds": time.perf_counter() - start,
        "source_sha256": {str(path.resolve()): sha256(path) for path in source_paths},
        "distance_note": "Squared Euclidean distance between unit descriptors, lower is closer. This is not a probability or calibrated confidence.",
        "limitations": ["No unknown-place rejection or correctness guarantee; the closest candidate is always returned.",
                        "This command has no place-identity labels, so it does not measure Recall or accuracy.",
                        "If the query file is also in the gallery, an exact self-match is possible and does not demonstrate revisit recognition."],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"teacher_loaded": False, "gallery_count": len(paths), "candidates": result["candidates"]}, ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
