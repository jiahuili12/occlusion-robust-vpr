"""Prepare a deterministic, city-balanced GSV-Cities continuation-training subset.

The official full ZIP is preserved. All CSV metadata and all views of selected
places are extracted. Dev places are disjoint from continuation-training places,
but were potentially seen during official checkpoint pretraining.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import random
import shutil
import stat
import time
import zipfile
import zlib

ROOT = Path(__file__).resolve().parent
REQUIRED = {"place_id", "year", "month", "northdeg", "city_id", "lat", "lon", "panoid"}


def safe_member(name: str) -> PurePosixPath:
    if "\\" in name or name.startswith("/") or any(p in {"..", "."} or ":" in p for p in name.split("/")):
        raise ValueError(f"Unsafe archive path: {name}")
    path = PurePosixPath(name)
    if not path.parts:
        raise ValueError("Empty archive member")
    return path


def destination(root: Path, member: str) -> Path:
    path = safe_member(member)
    target = root.joinpath(*path.parts).resolve()
    if not target.is_relative_to(root.resolve()):
        raise ValueError(f"Archive path escapes output root: {member}")
    return target


def canonical_member(info: zipfile.ZipInfo) -> str | None:
    parts = safe_member(info.filename).parts
    if stat.S_ISLNK(info.external_attr >> 16):
        raise ValueError(f"Symlinks are not allowed: {info.filename}")
    for index, part in enumerate(parts):
        if part in {"Images", "Dataframes"}:
            return str(PurePosixPath(*parts[index:]))
    return None


def image_key(member: str) -> tuple | None:
    path = PurePosixPath(member)
    if len(path.parts) != 3 or path.parts[0] != "Images" or path.suffix.lower() not in {".jpg", ".jpeg"}:
        return None
    parts = path.stem.split("_", 7)
    if len(parts) != 8:
        raise ValueError(f"Unexpected official image filename: {member}")
    return (path.parts[1], int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4]), parts[7])


def read_places(archive: zipfile.ZipFile) -> tuple[dict[str, list[dict]], dict[str, zipfile.ZipInfo], list[str]]:
    members: dict[str, zipfile.ZipInfo] = {}
    image_index = {}
    for info in archive.infolist():
        name = canonical_member(info)
        if info.is_dir() or name is None:
            continue
        if name in members:
            raise ValueError(f"Duplicate canonical archive member: {name}")
        members[name] = info
        key = image_key(name)
        if key is not None:
            if key in image_index:
                raise ValueError(f"Duplicate capture metadata: {key}")
            image_index[key] = name
    csv_names = sorted(n for n in members if n.startswith("Dataframes/") and n.lower().endswith(".csv"))
    if not csv_names:
        raise ValueError("Archive contains no official Dataframes/*.csv")
    groups = defaultdict(list)
    for name in csv_names:
        city = PurePosixPath(name).stem
        with archive.open(members[name]) as raw:
            reader = csv.DictReader(io.TextIOWrapper(raw, encoding="utf-8-sig", newline=""))
            if not REQUIRED.issubset(reader.fieldnames or []):
                raise ValueError(f"Official CSV schema missing columns: {name}")
            for row in reader:
                place_id = int(row["place_id"])
                key = (city, place_id, int(row["year"]), int(row["month"]), int(row["northdeg"]), row["panoid"])
                if key not in image_index:
                    raise ValueError(f"CSV capture has no image in archive: {key}")
                groups[f"{city}:{place_id:07d}"].append({
                    "member": image_index[key], "year": int(row["year"]),
                    "month": int(row["month"]), "panoid": row["panoid"],
                    "latitude": float(row["lat"]), "longitude": float(row["lon"]),
                })
    eligible = defaultdict(list)
    for key, captures in sorted(groups.items()):
        filenames = [capture["member"] for capture in captures]
        if len(set(filenames)) != len(filenames):
            raise ValueError(f"Duplicate CSV image rows for {key}")
        if len(captures) < 4:
            continue
        city = key.split(":", 1)[0]
        eligible[city].append({"place_key": key, "city": city, "captures": sorted(captures, key=lambda c: c["member"])})
    return dict(eligible), members, csv_names


def balanced_take(by_city: dict[str, list[dict]], count: int, seed: int) -> tuple[list[dict], dict[str, list[dict]]]:
    if count < 1 or count > sum(map(len, by_city.values())):
        raise ValueError(f"Requested {count} places from only {sum(map(len, by_city.values()))} eligible places")
    rng = random.Random(seed)
    pools = {city: list(values) for city, values in sorted(by_city.items())}
    for pool in pools.values():
        rng.shuffle(pool)
    cities = list(pools)
    rng.shuffle(cities)
    selected = []
    while len(selected) < count:
        for city in cities:
            if pools[city]:
                selected.append(pools[city].pop())
                if len(selected) == count:
                    break
    return sorted(selected, key=lambda p: p["place_key"]), pools


def existing_valid(path: Path, info: zipfile.ZipInfo) -> bool:
    if not path.is_file() or path.stat().st_size != info.file_size:
        return False
    checksum = 0
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            checksum = zlib.crc32(chunk, checksum)
    return (checksum & 0xFFFFFFFF) == info.CRC


def extract_member(archive: zipfile.ZipFile, info: zipfile.ZipInfo, root: Path, name: str) -> Path:
    target = destination(root, name)
    target.parent.mkdir(parents=True, exist_ok=True)
    if existing_valid(target, info):
        return target
    temporary = target.with_name(target.name + ".part")
    with archive.open(info) as source, temporary.open("wb") as output:
        shutil.copyfileobj(source, output, length=1024 * 1024)
    # zipfile checks the source CRC while reading; also verify the extracted size.
    if temporary.stat().st_size != info.file_size:
        raise ValueError(f"Extraction size mismatch: {name}")
    temporary.replace(target)
    return target


def manifest_for(places: list[dict], split: str, output: Path, archive: Path, seed: int, provenance: dict) -> dict:
    rows = []
    for place in places:
        images = [str(destination(output, c["member"])) for c in place["captures"]]
        rows.append({
            "place_key": place["place_key"], "city": place["city"], "images": images,
            "captures": [{**c, "image": str(destination(output, c["member"]))} for c in place["captures"]],
        })
    identity = [{"place_key": r["place_key"], "members": [c["member"] for c in r["captures"]]} for r in rows]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return {
        "schema_version": 1, "dataset": "GSV-Cities", "split": split, "seed": seed,
        "selection": "deterministic approximately equal number of places per city; minimum 4 images per place; all available views retained",
        "place_count": len(rows), "image_count": sum(len(p["images"]) for p in rows),
        "cities": dict(sorted(Counter(p["city"] for p in rows).items())),
        "manifest_fingerprint": fingerprint, "archive": str(archive.resolve()),
        "archive_sha256": provenance.get("sha256"),
        "source": "https://www.kaggle.com/datasets/amaralibey/gsv-cities",
        "official_pretraining_overlap": "Both train and dev come from official checkpoint pretraining data. Dev is held out ONLY from this continuation-training experiment, not an unseen-pretraining benchmark.",
        "evaluation_boundary": "SPEDTEST is not used for training, selection, early stopping or hyperparameter tuning.",
        "created_utc": datetime.now(timezone.utc).isoformat(), "places": rows,
    }


def prepare(archive_path: Path, output: Path, train_places: int = 4000, dev_places: int = 500, seed: int = 20261012) -> tuple[dict, dict]:
    archive_path, output = archive_path.resolve(), output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    provenance_path = archive_path.parent / "gsv_asset_manifest.json"
    provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else {}
    if provenance.get("bytes") and archive_path.stat().st_size != provenance["bytes"]:
        raise ValueError("Archive size differs from completed download manifest")
    print("Indexing official ZIP and CSV metadata...", flush=True)
    with zipfile.ZipFile(archive_path) as archive:
        eligible, members, csv_names = read_places(archive)
        print(f"Eligible: {sum(map(len, eligible.values())):,} places across {len(eligible)} cities", flush=True)
        dev, remaining = balanced_take(eligible, dev_places, seed)
        train, _ = balanced_take(remaining, train_places, seed + 1)
        train_ids, dev_ids = {p["place_key"] for p in train}, {p["place_key"] for p in dev}
        if train_ids & dev_ids:
            raise ValueError("Training and dev place IDs overlap")
        selected = sorted(set(csv_names + [c["member"] for p in train + dev for c in p["captures"]]))
        print(f"Extracting {len(selected):,} files ({train_places} train + {dev_places} dev places)...", flush=True)
        previous = time.monotonic()
        for index, name in enumerate(selected, 1):
            extract_member(archive, members[name], output, name)
            now = time.monotonic()
            if now - previous > 15 or index == len(selected):
                print(f"Extracted/verified {index:,}/{len(selected):,} files", flush=True)
                previous = now
    manifests = []
    for split, places in (("train", train), ("dev", dev)):
        manifest = manifest_for(places, split, output, archive_path, seed, provenance)
        target = output / f"{split}_manifest.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(target)
        manifests.append(manifest)
        print(f"{split}: {manifest['place_count']} places, {manifest['image_count']} images -> {target}", flush=True)
    return tuple(manifests)


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ROOT / "downloads" / "gsv-cities.zip")
    parser.add_argument("--output-data", type=Path, default=ROOT / "data" / "gsv_subset")
    parser.add_argument("--train-places", type=int, default=4000)
    parser.add_argument("--dev-places", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261012)
    args = parser.parse_args()
    prepare(args.archive, args.output_data, args.train_places, args.dev_places, args.seed)
