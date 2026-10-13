"""Freeze a chronological retrieval split held out from continuation training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

STAGE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VPR_PROJECT_ROOT", STAGE.parent))
DATASET = "GSV-Cities-continuation-dev-cross-date"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def date(capture):
    year, month = capture["year"], capture["month"]
    if not isinstance(year, int) or not isinstance(month, int) or not 1 <= month <= 12:
        raise ValueError("Invalid capture date")
    return year, month


def ordered_captures(place):
    captures = place.get("captures", [])
    if not captures:
        raise ValueError(f"Missing capture metadata: {place['place_key']}")
    if {str(Path(c["image"]).resolve()) for c in captures} != {str(Path(p).resolve()) for p in place["images"]}:
        raise ValueError(f"Capture metadata does not cover all images: {place['place_key']}")
    return sorted(captures, key=lambda c: (date(c), c["panoid"], c["member"]))


def distance_m(a, b):
    lat1, lat2 = math.radians(a["latitude"]), math.radians(b["latitude"])
    dlat, dlon = lat2 - lat1, math.radians(b["longitude"] - a["longitude"])
    return 6371000 * 2 * math.asin(min(1, math.sqrt(math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2)))


def build_protocol(dev_path, train_path, expected_places=500):
    dev_path, train_path = Path(dev_path).resolve(), Path(train_path).resolve()
    dev, train = (json.loads(path.read_text(encoding="utf-8-sig")) for path in (dev_path, train_path))
    if dev.get("split") != "dev" or train.get("split") != "train":
        raise ValueError("Expected dev and train manifests")
    places = sorted(dev["places"], key=lambda p: p["place_key"])
    keys = [p["place_key"] for p in places]
    if len(places) != expected_places or len(set(keys)) != len(keys):
        raise ValueError("Unexpected or duplicate development places")
    train_keys = {p["place_key"] for p in train["places"]}
    train_paths = {str(Path(i).resolve()).casefold() for p in train["places"] for i in p["images"]}
    train_panos = {c["panoid"] for p in train["places"] for c in p.get("captures", [])}
    if set(keys) & train_keys:
        raise ValueError("Training and development place identities overlap")
    references, queries = [], []
    for place in places:
        captures = ordered_captures(place)
        for c in captures:
            if str(Path(c["image"]).resolve()).casefold() in train_paths or c["panoid"] in train_panos:
                raise ValueError(f"Development image/panorama overlaps training: {place['place_key']}")
        first_date, last_date = date(captures[0]), date(captures[-1])
        if first_date >= last_date:
            raise ValueError(f"No cross-month revisit for {place['place_key']}")
        first = next(c for c in captures if date(c) == first_date)
        candidates = [c for c in captures if date(c) == last_date and c["panoid"] != first["panoid"]]
        if not candidates:
            raise ValueError(f"No distinct latest panorama for {place['place_key']}")
        for target, capture in ((references, first), (queries, candidates[0])):
            image_path = Path(capture["image"]).resolve()
            record = {key: capture[key] for key in ("year", "month", "panoid", "latitude", "longitude", "member")}
            record.update(path=str(image_path), image_sha256=sha256(image_path), place_key=place["place_key"], city=place["city"])
            target.append(record)
    all_paths = [r["path"].casefold() for r in references + queries]
    if len(set(all_paths)) != len(all_paths):
        raise ValueError("Duplicated reference/query image")
    aliases = []
    for i, query in enumerate(queries):
        for j, reference in enumerate(references):
            if i != j and query["city"] == reference["city"]:
                distance = distance_m(query, reference)
                if distance <= 25:
                    aliases.append({"query_index": i, "reference_index": j, "distance_m": round(distance, 3)})
    return {
        "schema_version": 1, "dataset": DATASET,
        "protocol": "One earliest-month gallery and one latest-month query per development place; ties ordered by panorama id then archive member; distinct panorama required; exact place-id positives.",
        "source_dev_manifest": str(dev_path), "source_dev_manifest_sha256": sha256(dev_path),
        "source_train_manifest": str(train_path), "source_train_manifest_sha256": sha256(train_path),
        "source_dev_fingerprint": dev.get("manifest_fingerprint"),
        "reference_count": len(references), "query_count": len(queries),
        "references": references, "queries": queries, "positives": [[i] for i in range(len(queries))],
        "training_place_overlap": 0, "training_image_overlap": 0, "training_panorama_overlap": 0,
        "nearby_nonpositive_gallery_within_25m": aliases,
        "limitations": [
            "Held out from this continuation experiment only; official checkpoint pretraining may include these places.",
            "Ground truth uses GSV place identity rather than a geographic radius. Nearby distinct identities may create false negatives; nearby gallery alternatives are audited above.",
            "One reference and one query per place is a compact development protocol, not a full GSV-Cities benchmark.",
            "Used for distillation-weight selection, never presented as untouched final-test performance.",
        ],
    }


def validate_protocol(protocol, check_images=True):
    if protocol.get("dataset") != DATASET:
        raise ValueError("This evaluator accepts only the GSV continuation development protocol")
    for source in ("dev", "train"):
        if sha256(protocol[f"source_{source}_manifest"]) != protocol[f"source_{source}_manifest_sha256"]:
            raise ValueError(f"Source {source} manifest changed")
    references, queries = protocol["references"], protocol["queries"]
    if not references or len(references) != len(queries) or len(queries) != len(protocol["positives"]):
        raise ValueError("Unmatched development reference/query/positive counts")
    if len(references) != protocol["reference_count"] or len(queries) != protocol["query_count"]:
        raise ValueError("Declared protocol count mismatch")
    used_paths = set()
    used_keys = set()
    for i, (r, q) in enumerate(zip(references, queries)):
        if r["place_key"] != q["place_key"] or protocol["positives"][i] != [i]:
            raise ValueError("Invalid same-place ground truth")
        if r["place_key"] in used_keys or date(r) >= date(q) or r["panoid"] == q["panoid"]:
            raise ValueError("Invalid chronological identity split")
        used_keys.add(r["place_key"])
        for record in (r, q):
            path = str(Path(record["path"]).resolve()).casefold()
            if path in used_paths:
                raise ValueError("Image reused across protocol rows")
            used_paths.add(path)
            if check_images and sha256(record["path"]) != record["image_sha256"]:
                raise ValueError(f"Development image changed: {record['path']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data_root = PROJECT / "stage02_augmentation_baseline/data/gsv_subset"
    parser.add_argument("--dev-manifest", type=Path, default=data_root / "dev_manifest.json")
    parser.add_argument("--train-manifest", type=Path, default=data_root / "train_manifest.json")
    parser.add_argument("--output", type=Path, default=STAGE / "data/dev_protocol.json")
    parser.add_argument("--expected-places", type=int, default=500)
    args = parser.parse_args()
    protocol = build_protocol(args.dev_manifest, args.train_manifest, args.expected_places)
    if args.output.exists():
        existing = json.loads(args.output.read_text(encoding="utf-8-sig"))
        if existing != protocol:
            raise ValueError("Existing development protocol differs; use a new output path rather than rewriting a frozen protocol")
        print(f"Verified existing protocol: {args.output}", flush=True)
    else:
        write_json(args.output, protocol)
        print(f"Prepared {protocol['query_count']} cross-date pairs: {args.output}", flush=True)
    print(f"Nearby nonpositive gallery aliases within 25 m: {len(protocol['nearby_nonpositive_gallery_within_25m'])}", flush=True)


if __name__ == "__main__":
    main()
