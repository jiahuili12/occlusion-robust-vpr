"""Reproduce MixVPR retrieval on SPEDTEST or an explicitly supplied MSLS-val."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import io
import json
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torchvision
from PIL import Image, ImageDraw, ImageOps
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.data import ImageDataset, load_msls, load_sped, validate_official_protocol
from src.metrics import recall_at_k, retrieve
from src.model import image_transform, load_model
from src.provenance import sha256, upstream_revision, write_json

STAGE = Path(__file__).resolve().parent
PAPER_SPED = {"R@1": 85.2, "R@5": 92.1, "R@10": 94.6}


def fingerprint(paths):
    # Bytes rather than mtime prevent reusing features after silent image changes.
    return hashlib.sha256("\n".join(f"{p.as_posix()}:{sha256(p)}" for p in paths).encode()).hexdigest()


def extract(model, paths, args, output, label, checkpoint_hash):
    source_hashes = {
        str(p.relative_to(STAGE)): sha256(p)
        for p in [STAGE / "src/model.py", STAGE / "src/data.py",
                  STAGE / "upstream/MixVPR/models/backbones/resnet.py",
                  STAGE / "upstream/MixVPR/models/aggregators/mixvpr.py"]
    }
    metadata = {
        "checkpoint_sha256": checkpoint_hash, "image_fingerprint": fingerprint(paths),
        "interpolation": args.interpolation, "size": [320, 320], "precision": "float32",
        "torch": torch.__version__, "torchvision": torchvision.__version__,
        "source_hashes": source_hashes, "count": len(paths),
    }
    feature_path, meta_path = output / f"{label}_features.npy", output / f"{label}_features.json"
    if args.reuse_cache and feature_path.exists() and meta_path.exists():
        if json.loads(meta_path.read_text()) == metadata:
            features = np.load(feature_path, allow_pickle=False)
            if features.shape == (len(paths), 4096) and np.isfinite(features).all():
                print(f"Verified cache: {label}")
                return features, None
        print(f"Cache changed or invalid; extracting {label} again")
    loader = DataLoader(
        ImageDataset(paths, image_transform(args.interpolation)), batch_size=args.batch_size,
        shuffle=False, num_workers=args.workers, pin_memory=args.device == "cuda",
    )
    features = np.empty((len(paths), 4096), dtype=np.float32)
    start = time.perf_counter()
    with torch.inference_mode():
        for images, indices in tqdm(loader, desc=f"Extract {label}", mininterval=2):
            descriptors = model(images.to(args.device, non_blocking=True))
            features[indices.numpy()] = descriptors.cpu().numpy()
    elapsed = time.perf_counter() - start
    if not np.isfinite(features).all():
        raise RuntimeError("Model produced non-finite features")
    if not np.allclose(np.linalg.norm(features, axis=1), 1, atol=1e-4):
        raise RuntimeError("Expected normalized descriptors from official MixVPR")
    np.save(feature_path, features, allow_pickle=False)
    write_json(meta_path, metadata)
    return features, elapsed


def thumbnail(path):
    with Image.open(path) as source:
        preview = ImageOps.contain(source.convert("RGB"), (320, 220))
        stream = io.BytesIO()
        preview.save(stream, format="JPEG", quality=82)
    return "data:image/jpeg;base64," + base64.b64encode(stream.getvalue()).decode()


def write_report(output, result, benchmark, predictions, distances, hits):
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["query_index", "query_path", "rank", "reference_index", "reference_path", "squared_l2", "is_positive"])
        for q, (row, dists) in enumerate(zip(predictions, distances)):
            for rank, (r, distance) in enumerate(zip(row, dists), 1):
                writer.writerow([q, str(benchmark.queries[q]), rank, int(r), str(benchmark.references[r]),
                                 float(distance), int(r in benchmark.positives[q])])
    examples = list(np.flatnonzero(hits[1])[:6]) + list(np.flatnonzero(~hits[1])[:6])
    sections = []
    sheet = Image.new("RGB", (960, max(1, len(examples)) * 210), "#101820")
    draw = ImageDraw.Draw(sheet)
    for row, q in enumerate(examples):
        matched = int(predictions[q, 0])
        positive = benchmark.positives[q][0]
        label = "CORRECT" if hits[1][q] else "INCORRECT"
        panels = [("Query", benchmark.queries[q]), (f"Top-1 {label}", benchmark.references[matched]),
                  ("Ground-truth reference", benchmark.references[positive])]
        cards = []
        for col, (title, path) in enumerate(panels):
            with Image.open(path) as source:
                preview = ImageOps.contain(source.convert("RGB"), (312, 175))
                sheet.paste(preview, (col * 320 + 4, row * 210 + 27))
            draw.text((col * 320 + 5, row * 210 + 7), f"q{q} | {title}", fill="#77ddaa" if hits[1][q] else "#ffb199")
            cards.append(f'<figure><img src="{thumbnail(path)}"><figcaption>{html.escape(title)}<br>{html.escape(path.name)}</figcaption></figure>')
        sections.append(f'<article><h3>Query {q}: {label}</h3><div class="images">{"".join(cards)}</div></article>')
    sheet.save(output / "retrieval_examples.jpg", quality=92)
    paper = result.get("paper_reference", {})
    rows = "".join(f"<tr><td>{key}</td><td>{value:.2f}%</td><td>{paper.get(key, 'n/a')}</td></tr>" for key, value in result["recall_percent"].items())
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>MixVPR reproduction</title>
<style>body{{font:16px system-ui;margin:36px auto;max-width:1100px;background:#f5f7fa;color:#152438}}h1{{font-size:30px}}table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:12px;border-bottom:1px solid #ddd;text-align:left}}article{{background:white;padding:18px;margin:20px 0;border-radius:12px}}.images{{display:flex;gap:12px}}figure{{margin:0;flex:1;min-width:0}}img{{width:100%;height:210px;object-fit:contain;background:#e8edf3}}figcaption{{font-size:13px;margin-top:6px}}.note{{padding:16px;background:#e9eff7;border-radius:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere}}</style>
<h1>Stage 01 · MixVPR baseline reproduction</h1><p>{html.escape(benchmark.name)} | {len(benchmark.references)} references | {len(benchmark.queries)} queries | ResNet50 / 4096D</p>
<p class="note">Official pretrained checkpoint, evaluated without fine-tuning. No artificial occlusion was added in this stage. Reference and query images are separate captures. Similarity is not a calibrated probability.</p>
<table><tr><th>Metric</th><th>Measured</th><th>Paper reference (%)</th></tr>{rows}</table>
<p>Protocol: {html.escape(benchmark.protocol)}</p><p>Resize: {argsafe(result['interpolation'])}; FP32; exact squared-L2 search. Paper numbers are rounded reference values, not a guarantee of exact equality with a released checkpoint.</p>
<h2>Examples: first six correct and first six incorrect queries, in dataset order</h2>{''.join(sections)}
<h2>Reproducibility record</h2><pre>{html.escape(json.dumps(result, indent=2, ensure_ascii=False))}</pre></html>'''
    (output / "report.html").write_text(document, encoding="utf-8")


def argsafe(value):
    return html.escape(str(value))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=["sped", "msls"], default="sped")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=STAGE / "weights/mixvpr_resnet50_4096.ckpt")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--interpolation", choices=["bilinear", "bicubic"], default="bilinear")
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--reuse-cache", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("batch-size must be positive; workers must be nonnegative")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Run doctor.py.")
    torch.manual_seed(190223)
    np.random.seed(190223)
    torch.set_num_threads(8)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.dataset == "sped":
        benchmark = load_sped(args.data_root or STAGE / "data")
    else:
        if args.data_root is None:
            parser.error("MSLS needs --data-root pointing to the folder containing train_val")
        benchmark = load_msls(args.data_root, STAGE / "upstream/MixVPR/datasets/msls_val")
    validate_official_protocol(benchmark)
    output = args.output or STAGE / "outputs" / f"{args.dataset}_{args.interpolation}"
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = sha256(args.checkpoint)
    hashes_path = STAGE / "asset_hashes.json"
    if checkpoint_hash != json.loads(hashes_path.read_text())["weights"]:
        raise RuntimeError("Stage 01 requires the official checkpoint; its SHA256 does not match")
    model = load_model(args.checkpoint, args.device)
    ref, reference_seconds = extract(model, benchmark.references, args, output, "references", checkpoint_hash)
    query, query_seconds = extract(model, benchmark.queries, args, output, "queries", checkpoint_hash)
    start = time.perf_counter()
    predictions, distances = retrieve(query, ref, top_k=10, device=args.device)
    search_seconds = time.perf_counter() - start
    metrics, hits = recall_at_k(predictions, benchmark.positives)
    result = {
        "created_utc": datetime.now(timezone.utc).isoformat(), "dataset": benchmark.name,
        "evaluation_type": "official_pretrained_checkpoint_reproduction_no_training",
        "reference_count": len(ref), "query_count": len(query), "descriptor_dimensions": 4096,
        "protocol": benchmark.protocol, "interpolation": args.interpolation, "precision": "float32",
        "recall_percent": metrics, "correct_query_counts": {f"R@{k}": int(v.sum()) for k, v in hits.items()},
        "paper_reference": PAPER_SPED if args.dataset == "sped" else {"R@1": 88.2, "R@5": 93.1, "R@10": 94.3},
        "reference_source": "https://arxiv.org/html/2303.02190v1" if args.dataset == "sped" else "https://github.com/amaralibey/MixVPR",
        "checkpoint_sha256": checkpoint_hash,
        "upstream_commit": upstream_revision(STAGE / "upstream/MixVPR"),
        "upstream_model_source_sha256": {name: sha256(STAGE / "upstream/MixVPR" / name) for name in ["models/backbones/resnet.py", "models/aggregators/mixvpr.py"]},
        "ground_truth_sha256": hashlib.sha256(json.dumps(benchmark.positives).encode()).hexdigest(),
        "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "torch": torch.__version__, "torchvision": torchvision.__version__, "python": platform.python_version(),
        "batch_size": args.batch_size, "workers": args.workers,
        "reference_extraction_seconds": reference_seconds, "query_extraction_seconds": query_seconds,
        "search_seconds": search_seconds,
        "timing_note": "Extraction includes image loading, transfer and inference; not a latency benchmark. None means cache reuse.",
    }
    write_json(output / "metrics.json", result)
    write_json(output / "image_manifest.json", {
        "references": [str(p) for p in benchmark.references], "queries": [str(p) for p in benchmark.queries],
        "positives": benchmark.positives,
    })
    write_report(output, result, benchmark, predictions, distances, hits)
    print(json.dumps(metrics, indent=2))
    print(f"Report: {output / 'report.html'}")


if __name__ == "__main__":
    main()
