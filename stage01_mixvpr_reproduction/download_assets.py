"""Download the published checkpoint and complete SPEDTEST benchmark.

Uses public links cited by the original authors/benchmark maintainers. No login,
credential discovery, scraping of private pages, or replacement synthetic data.
"""
from __future__ import annotations

import argparse
import json
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

from src.provenance import sha256, write_json

STAGE = Path(__file__).resolve().parent
ASSETS = {
    "weights": {
        "url": "https://drive.usercontent.google.com/download?id=1vuz3PvnR7vxnDDLQrdHJaOA04SQrtk5L&export=download&confirm=t",
        "path": "weights/mixvpr_resnet50_4096.ckpt",
        "bytes": 43747109,
        "source": "https://github.com/amaralibey/MixVPR/blob/main/README.md",
    },
    "sped": {
        "url": "https://surfdrive.surf.nl/files/index.php/s/sbZRXzYe3l0v67W/download?path=%2F&files=SPEDTEST.zip",
        "path": "downloads/SPEDTEST.zip",
        "bytes": 43618655,
        "source": "https://github.com/gmberton/VPR-datasets-downloader/blob/main/download_sped.py",
    },
}


def download(name: str, spec: dict, hashes: dict):
    destination = STAGE / spec["path"]
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not destination.is_file():
        partial = destination.with_name(destination.name + ".part")
        # Restart incomplete downloads. Final files are only installed atomically.
        with requests.get(spec["url"], stream=True, timeout=(20, 120)) as response:
            response.raise_for_status()
            if "text/html" in response.headers.get("Content-Type", ""):
                raise RuntimeError(f"{name}: received an HTML page, not the public asset")
            with partial.open("wb") as stream, tqdm(total=spec["bytes"], unit="B", unit_scale=True, desc=name) as bar:
                for chunk in response.iter_content(1024 * 1024):
                    if chunk:
                        stream.write(chunk)
                        bar.update(len(chunk))
        if partial.stat().st_size != spec["bytes"]:
            raise RuntimeError(f"{name}: unexpected byte count; preserving .part for inspection")
        if name in hashes and sha256(partial) != hashes[name]:
            raise RuntimeError(f"{name}: SHA256 mismatch; download not accepted")
        partial.replace(destination)
    if destination.stat().st_size != spec["bytes"]:
        raise RuntimeError(f"{name}: existing file size mismatch; no file overwritten")
    digest = sha256(destination)
    if name in hashes and digest != hashes[name]:
        raise RuntimeError(f"{name}: existing file SHA256 mismatch")
    return {**spec, "sha256": digest}


def extract_sped(archive: Path, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    with zipfile.ZipFile(archive) as zipped:
        for member in zipped.infolist():
            target = (root / member.filename).resolve()
            if not target.is_relative_to(root):
                raise ValueError(f"Unsafe archive path: {member.filename}")
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            # Read through ZipFile to check CRC even on an existing extraction.
            data = zipped.read(member)
            if not target.exists() or target.read_bytes() != data:
                temporary = target.with_name(target.name + ".part")
                temporary.write_bytes(data)
                temporary.replace(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=["all", "weights", "sped"], default="all")
    args = parser.parse_args()
    hash_file = STAGE / "asset_hashes.json"
    hashes = json.loads(hash_file.read_text())
    if set(ASSETS) - set(hashes):
        raise ValueError("Missing pinned asset hashes")
    manifest_path = STAGE / "downloads" / "asset_manifest.json"
    records = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    for name, spec in ASSETS.items():
        if args.only in ("all", name):
            records[name] = download(name, spec, hashes)
    if args.only in ("all", "sped"):
        extract_sped(STAGE / ASSETS["sped"]["path"], STAGE / "data")
        from src.data import load_sped, validate_official_protocol
        benchmark = validate_official_protocol(load_sped(STAGE / "data"))
        print(f"Verified SPEDTEST: {len(benchmark.references)} references + {len(benchmark.queries)} queries")
    write_json(STAGE / "downloads" / "asset_manifest.json", records)
    print("Assets verified; provenance recorded in downloads/asset_manifest.json")


if __name__ == "__main__":
    main()
