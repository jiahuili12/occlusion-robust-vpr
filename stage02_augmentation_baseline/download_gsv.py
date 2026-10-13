"""Download the public official Kaggle GSV-Cities archive, resumably.

No credentials, cookies or access-control workarounds are used. A completed
archive is retained so later stages can expand the training subset.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time
from datetime import datetime, timezone
import requests

URL = "https://www.kaggle.com/api/v1/datasets/download/amaralibey/gsv-cities"
EXPECTED_BYTES = 23419022875
ROOT = Path(__file__).resolve().parent


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def download(target: Path, expected_bytes: int = EXPECTED_BYTES, retries: int = 12) -> dict:
    target = target.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(target.suffix + ".part")
    manifest = target.parent / "gsv_asset_manifest.json"
    if target.exists() and target.stat().st_size != expected_bytes:
        raise ValueError(f"Existing completed archive has unexpected size: {target}")
    if not target.exists():
        for attempt in range(retries):
            offset = partial.stat().st_size if partial.exists() else 0
            if offset == expected_bytes:
                break
            if offset > expected_bytes:
                raise ValueError("Partial archive exceeds expected size; inspect manually")
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            try:
                print(f"Request {attempt + 1}/{retries}: resume at {offset:,}/{expected_bytes:,} bytes", flush=True)
                with requests.get(URL, headers=headers, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    kind = response.headers.get("Content-Type", "").lower()
                    if "html" in kind or "json" in kind:
                        raise ValueError(f"Expected a ZIP, received {kind}")
                    if response.status_code == 206:
                        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
                        if not match or int(match[1]) != offset or int(match[3]) != expected_bytes:
                            raise ValueError("Server returned inconsistent Content-Range")
                        if int(match[2]) != expected_bytes - 1:
                            raise ValueError("Server returned an incomplete requested range")
                        mode = "ab" if offset else "wb"
                    elif response.status_code == 200:
                        length = response.headers.get("Content-Length")
                        if length and int(length) != expected_bytes:
                            raise ValueError(f"Archive size changed: server advertises {length}")
                        if offset:
                            print("Server ignored Range; restarting partial archive safely", flush=True)
                        offset, mode = 0, "wb"
                    else:
                        raise ValueError(f"Unexpected HTTP status {response.status_code}")
                    count = offset
                    start = previous = time.monotonic()
                    with partial.open(mode) as output:
                        for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                            if not chunk:
                                continue
                            if count == 0 and not chunk.startswith(b"PK\x03\x04"):
                                raise ValueError("Downloaded payload is not a ZIP archive")
                            count += len(chunk)
                            if count > expected_bytes:
                                raise ValueError("Download exceeds pinned archive byte size")
                            output.write(chunk)
                            now = time.monotonic()
                            if now - previous >= 15:
                                rate = (count - offset) / max(now - start, 0.001) / 1e6
                                print(f"{100 * count / expected_bytes:.1f}% | {count / 1e9:.2f}/{expected_bytes / 1e9:.2f} GB | {rate:.1f} MB/s", flush=True)
                                previous = now
                        output.flush()
                        os.fsync(output.fileno())
                    if count != expected_bytes:
                        raise requests.exceptions.ConnectionError(f"Incomplete transfer: {count}/{expected_bytes}")
                    break
            except (requests.exceptions.RequestException, OSError) as error:
                print(f"Transfer interrupted: {type(error).__name__}: {error}", flush=True)
                if attempt + 1 == retries:
                    raise
                time.sleep(min(2 ** attempt, 30))
        if not partial.exists() or partial.stat().st_size != expected_bytes:
            raise ValueError("Archive is incomplete")
        partial.replace(target)
    print("Computing archive SHA-256 (about 23 GB)...", flush=True)
    digest = sha256(target)
    if manifest.exists():
        previous = json.loads(manifest.read_text(encoding="utf-8"))
        if previous.get("sha256") and previous["sha256"] != digest:
            raise ValueError("Completed archive differs from previously recorded SHA-256")
    record = {
        "dataset": "GSV-Cities", "source": URL,
        "source_page": "https://www.kaggle.com/datasets/amaralibey/gsv-cities",
        "path": str(target), "bytes": target.stat().st_size, "sha256": digest,
        "sha256_status": "locally computed; publisher checksum not supplied",
        "completed_utc": datetime.now(timezone.utc).isoformat(),
    }
    temporary = manifest.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest)
    print(json.dumps(record, indent=2), flush=True)
    return record


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "downloads" / "gsv-cities.zip")
    parser.add_argument("--retries", type=int, default=12)
    args = parser.parse_args()
    download(args.output, retries=args.retries)
