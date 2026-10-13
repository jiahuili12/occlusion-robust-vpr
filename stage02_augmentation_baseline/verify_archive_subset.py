"""Read-only crosscheck of remote GSV subset against the completed official ZIP.

Writes a separate audit JSON; never edits the images, training manifests or
download sidecar. The downloader's recorded full-archive SHA256 is reused rather
than unnecessarily hashing 23 GB again. ZIP central-directory CRC/size metadata
must match every selected image from remote extraction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import zipfile

from prepare_gsv import canonical_member


def file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(manifest: dict, split: str) -> tuple[dict[str, tuple[int, int]], set[str], str]:
    if manifest.get("split") != split or manifest.get("source_mode") != "official_public_zip_validated_byte_ranges":
        raise ValueError(f"Expected {split} manifest produced by remote extraction")
    places = manifest["places"]
    place_keys = [place["place_key"] for place in places]
    if len(set(place_keys)) != len(place_keys) or manifest["place_count"] != len(places):
        raise ValueError(f"Invalid {split} place count/duplicates")
    identity = [{"place_key": place["place_key"], "members": [capture["member"] for capture in place["captures"]]} for place in places]
    fingerprint = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    if fingerprint != manifest.get("manifest_fingerprint"):
        raise ValueError(f"{split} identity fingerprint mismatch")
    capture_names = [capture["member"] for place in places for capture in place["captures"]]
    if len(capture_names) != len(set(capture_names)) or manifest["image_count"] != len(capture_names):
        raise ValueError(f"Invalid {split} image count/duplicates")
    if any(len(place["images"]) != len(place["captures"]) for place in places):
        raise ValueError(f"{split} image/capture list lengths differ")
    selected = {}
    for row in manifest["selected_files"]:
        name = row["member"]
        if name in selected:
            raise ValueError(f"Duplicate selected file in {split}: {name}")
        if not re.fullmatch(r"[0-9a-fA-F]{8}", row["crc32"]):
            raise ValueError(f"Invalid selected CRC32: {name}")
        selected[name] = (int(row["bytes"]), int(row["crc32"], 16))
    if set(selected) != set(capture_names):
        raise ValueError(f"{split} selected_files differ from manifest captures")
    return selected, set(place_keys), fingerprint


def verify(archive_path: Path, data_root: Path, output: Path, expected_images: int | None = None) -> dict:
    archive_path, data_root, output = archive_path.resolve(), data_root.resolve(), output.resolve()
    sidecar_path = archive_path.parent / "gsv_asset_manifest.json"
    sidecar = read_json(sidecar_path)
    if Path(sidecar["path"]).resolve() != archive_path:
        raise ValueError("Completed downloader sidecar identifies a different archive")
    archive_bytes = archive_path.stat().st_size
    if archive_bytes != int(sidecar["bytes"]):
        raise ValueError("Archive byte size differs from completed downloader sidecar")
    archive_sha = sidecar["sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", archive_sha):
        raise ValueError("Completed sidecar contains an invalid SHA256")
    provenance_path = data_root / "remote_extraction_provenance.json"
    provenance = read_json(provenance_path)
    if archive_bytes != provenance["official_archive_bytes"]:
        raise ValueError("Remote extraction used a different archive byte size")

    all_selected = {}
    all_places = set()
    splits = {}
    protected_paths = {archive_path, sidecar_path, provenance_path}
    for split in ("train", "dev"):
        path = data_root / f"{split}_manifest.json"
        protected_paths.add(path)
        manifest = read_json(path)
        selected, places, fingerprint = verify_manifest(manifest, split)
        if manifest["remote_archive_bytes"] != archive_bytes:
            raise ValueError(f"{split} was extracted from a different-size archive")
        if fingerprint != provenance[f"{split}_fingerprint"]:
            raise ValueError(f"{split} fingerprint differs from remote extraction provenance")
        if set(selected) & set(all_selected) or places & all_places:
            raise ValueError("Train/dev images or place IDs overlap")
        all_selected.update(selected)
        all_places.update(places)
        splits[split] = {
            "manifest_path": str(path), "manifest_sha256": file_digest(path),
            "manifest_fingerprint": fingerprint, "places": len(places), "images": len(selected),
        }
    if output in protected_paths or output.suffix.lower() != ".json":
        raise ValueError("Audit output must be a separate JSON file")
    if expected_images is not None and len(all_selected) != expected_images:
        raise ValueError(f"Expected {expected_images} selected images, got {len(all_selected)}")

    found = set()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            name = canonical_member(info)
            if name not in all_selected:
                continue
            if name in found:
                raise ValueError(f"Duplicate selected canonical member in completed ZIP: {name}")
            if (info.file_size, info.CRC) != all_selected[name]:
                raise ValueError(f"Full ZIP and remote extraction CRC/size differ: {name}")
            found.add(name)
    if found != set(all_selected):
        missing = sorted(set(all_selected) - found)
        raise ValueError(f"Completed ZIP lacks {len(missing)} selected images; first: {missing[:3]}")
    identity = [{"member": name, "bytes": values[0], "crc32": f"{values[1]:08x}"} for name, values in sorted(all_selected.items())]
    result = {
        "status": "passed", "verified_utc": datetime.now(timezone.utc).isoformat(),
        "archive_path": str(archive_path), "archive_bytes": archive_bytes, "archive_sha256": archive_sha,
        "archive_sha256_source": "Reused completed downloader SHA256 sidecar; archive size checked, no redundant full-file rehash in this audit.",
        "download_completed_utc": sidecar.get("completed_utc"),
        "download_sidecar_path": str(sidecar_path), "download_sidecar_sha256": file_digest(sidecar_path),
        "remote_provenance_path": str(provenance_path), "remote_provenance_sha256": file_digest(provenance_path),
        "selected_images_verified": len(found), "selected_places_verified": len(all_places),
        "selected_crc_size_fingerprint": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest(),
        "checks": {
            "every_selected_canonical_member_exists": True,
            "every_selected_crc32_and_uncompressed_size_match": True,
            "split_identity_fingerprints_recomputed": True,
            "split_fingerprints_match_extraction_provenance": True,
            "train_dev_place_and_image_disjoint": True,
            "main_manifests_and_data_left_unchanged": True,
        },
        "scope": "Crosschecks official full-ZIP central-directory CRC/size against the per-image CRC/size already validated during remote extraction. This audit does not decompress/re-read training images.",
        "splits": splits,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + ".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output)
    print(json.dumps({"status": "passed", "selected_images": len(found), "archive_sha256": archive_sha, "output": str(output)}, indent=2), flush=True)
    return result


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--expected-images", type=int, default=38754)
    args = parser.parse_args()
    verify(args.archive, args.data_root, args.output or args.data_root / "subset_full_archive_crosscheck.json", args.expected_images)
