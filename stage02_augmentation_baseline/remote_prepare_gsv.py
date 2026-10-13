"""Prepare the same balanced GSV subset using parallel public ZIP byte ranges.

The full archive can continue downloading independently. Every extracted image
is validated against its official central-directory size and CRC before an atomic
write. Place-level coalescing avoids downloading the entire archive first.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import struct
import threading
import time
import zipfile
import zlib

import requests

from download_gsv import URL, EXPECTED_BYTES
from download_gsv_smoke import HTTPRanges
from prepare_gsv import balanced_take, destination, existing_valid, manifest_for, read_places


def decode_member(blob: bytes, blob_start: int, info: zipfile.ZipInfo) -> bytes:
    offset = info.header_offset - blob_start
    if offset < 0 or len(blob) - offset < 30:
        raise ValueError(f"Truncated local header: {info.filename}")
    fields = struct.unpack_from("<4s5H3I2H", blob, offset)
    signature, _, flags, compression, _, _, _, _, _, name_len, extra_len = fields
    if signature != b"PK\x03\x04" or flags & 1:
        raise ValueError(f"Invalid/encrypted ZIP member: {info.filename}")
    if compression != info.compress_type:
        raise ValueError(f"Central/local compression disagreement: {info.filename}")
    name_start = offset + 30
    if name_start + name_len + extra_len > len(blob):
        raise ValueError(f"Truncated variable local header: {info.filename}")
    header_name = blob[name_start:name_start+name_len].decode("utf-8" if flags & 0x800 else "cp437")
    if header_name != info.filename:
        raise ValueError(f"Central/local filename disagreement: {info.filename}")
    data_start = name_start + name_len + extra_len
    packed = blob[data_start:data_start+info.compress_size]
    if len(packed) != info.compress_size:
        raise ValueError(f"Truncated compressed payload: {info.filename}")
    if compression == zipfile.ZIP_STORED:
        raw = packed
    elif compression == zipfile.ZIP_DEFLATED:
        decoder = zlib.decompressobj(-15)
        raw = decoder.decompress(packed, info.file_size + 1)
        if len(raw) > info.file_size or decoder.unconsumed_tail:
            raise ValueError(f"Expanded data exceeds advertised size: {info.filename}")
        raw += decoder.flush()
        if not decoder.eof or decoder.unused_data:
            raise ValueError(f"Invalid deflate stream: {info.filename}")
    else:
        raise ValueError(f"Unsupported ZIP compression {compression}")
    if len(raw) != info.file_size or (zlib.crc32(raw) & 0xFFFFFFFF) != info.CRC:
        raise ValueError(f"Extracted CRC/size mismatch: {info.filename}")
    return raw


def choose_ranges(infos: list[zipfile.ZipInfo], ends: dict[int, int]) -> list[tuple[int, int, list[zipfile.ZipInfo]]]:
    infos = sorted(infos, key=lambda i: i.header_offset)
    begin, end = infos[0].header_offset, ends[infos[-1].header_offset]
    selected_bytes = sum(i.compress_size for i in infos)
    if end - begin <= selected_bytes * 2 + 65536:
        return [(begin, end, infos)]
    return [(i.header_offset, ends[i.header_offset], [i]) for i in infos]


class RangeClient:
    def __init__(self, public_redirect: str):
        self.public_redirect = public_redirect
        self.local = threading.local()
        self.bytes = 0
        self.requests = 0
        self.lock = threading.Lock()

    def get(self, begin: int, end: int) -> bytes:
        if not 0 <= begin < end <= EXPECTED_BYTES:
            raise ValueError("Invalid requested public byte span")
        if not hasattr(self.local, "session"):
            self.local.session = requests.Session()
        url = self.public_redirect
        for attempt in range(6):
            try:
                response = self.local.session.get(url, headers={"Range": f"bytes={begin}-{end-1}", "Accept-Encoding": "identity"}, timeout=(30, 90))
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {begin}-{end-1}/{EXPECTED_BYTES}":
                    raise ValueError("Server did not honor exact byte range")
                payload = response.content
                if len(payload) != end - begin:
                    raise ValueError("Range response length mismatch")
                with self.lock:
                    self.bytes += len(payload)
                    self.requests += 1
                return payload
            except (requests.exceptions.RequestException, ValueError):
                if attempt == 5:
                    raise
                url = URL if attempt >= 2 else self.public_redirect
                time.sleep(min(2 ** attempt, 10))


def write_raw(output: Path, canonical: str, raw: bytes) -> None:
    target = destination(output, canonical)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".remote.part")
    temporary.write_bytes(raw)
    temporary.replace(target)


def prepare_remote(output: Path, train_count: int, dev_count: int, seed: int, workers: int) -> tuple[dict, dict]:
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print("Indexing official ZIP central directory and CSV metadata...", flush=True)
    stream = HTTPRanges()
    with zipfile.ZipFile(stream) as archive:
        eligible, members, csv_names = read_places(archive)
        dev, remaining = balanced_take(eligible, dev_count, seed)
        train, _ = balanced_take(remaining, train_count, seed + 1)
        if {p["place_key"] for p in train} & {p["place_key"] for p in dev}:
            raise ValueError("Train/dev places overlap")
        offsets = sorted(i.header_offset for i in archive.infolist())
        ends = dict(zip(offsets, offsets[1:] + [archive.start_dir]))
        for name in csv_names:
            write_raw(output, name, archive.read(members[name]))
    client = RangeClient(stream.url)
    canonical_by_original = {info.filename: name for name, info in members.items()}
    all_places = train + dev
    all_ranges = []
    for place in all_places:
        pending = [members[c["member"]] for c in place["captures"] if not existing_valid(destination(output, c["member"]), members[c["member"]])]
        if pending:
            all_ranges.append(choose_ranges(pending, ends))
    bytes_to_fetch = sum(end - begin for ranges in all_ranges for begin, end, _ in ranges)
    images = sum(len(place["captures"]) for place in all_places)
    range_count = sum(len(ranges) for ranges in all_ranges)
    print(f"Plan: {train_count} train + {dev_count} dev places, {images:,} images; {range_count:,} requests, {bytes_to_fetch/1e9:.2f} GB", flush=True)

    def process(ranges):
        count = 0
        for begin, end, infos in ranges:
            blob = client.get(begin, end)
            for info in infos:
                raw = decode_member(blob, begin, info)
                write_raw(output, canonical_by_original[info.filename], raw)
                count += 1
        return count

    started = previous = time.monotonic()
    completed_images = completed_places = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process, ranges) for ranges in all_ranges]
        for future in as_completed(futures):
            completed_images += future.result()
            completed_places += 1
            now = time.monotonic()
            if now - previous > 15 or completed_places == len(all_ranges):
                print(f"Remote extraction: {completed_places:,}/{len(all_ranges):,} places; {completed_images:,} images; {client.bytes/1e9:.2f} GB; {client.bytes/max(now-started,0.001)/1e6:.1f} MB/s", flush=True)
                previous = now
    # Manifests are published only after every selected image passed CRC checks.
    for place in all_places:
        for capture in place["captures"]:
            if not existing_valid(destination(output, capture["member"]), members[capture["member"]]):
                raise ValueError(f"Final image CRC verification failed: {capture['member']}")
    manifests = []
    for split, places in (("train", train), ("dev", dev)):
        manifest = manifest_for(places, split, output, output / "REMOTE_PUBLIC_ARCHIVE", seed, {})
        manifest["archive"] = URL
        manifest["remote_archive_bytes"] = EXPECTED_BYTES
        manifest["archive_sha256"] = None
        manifest["integrity"] = "Each selected image validated against official ZIP central-directory CRC32 and uncompressed size; full archive SHA256 recorded separately after full download finishes."
        manifest["source_mode"] = "official_public_zip_validated_byte_ranges"
        manifest["selected_files"] = [
            {"member": c["member"], "bytes": members[c["member"]].file_size, "crc32": f"{members[c['member']].CRC:08x}"}
            for place in places for c in place["captures"]
        ]
        target = output / f"{split}_manifest.json"
        temporary = target.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        temporary.replace(target)
        manifests.append(manifest)
        print(f"{split}: {manifest['place_count']} places, {manifest['image_count']} images -> {target}", flush=True)
    provenance = {
        "source": URL, "source_page": "https://www.kaggle.com/datasets/amaralibey/gsv-cities",
        "official_archive_bytes": EXPECTED_BYTES, "range_payload_bytes": client.bytes,
        "range_requests": client.requests, "metadata_bytes_transferred": stream.transferred,
        "train_fingerprint": manifests[0]["manifest_fingerprint"], "dev_fingerprint": manifests[1]["manifest_fingerprint"],
        "integrity": manifests[0]["integrity"],
    }
    (output / "remote_extraction_provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
    return tuple(manifests)


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-data", type=Path, required=True)
    parser.add_argument("--train-places", type=int, default=4000)
    parser.add_argument("--dev-places", type=int, default=500)
    parser.add_argument("--seed", type=int, default=20261012)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.workers < 1 or args.workers > 16:
        parser.error("--workers must be between 1 and 16")
    prepare_remote(args.output_data, args.train_places, args.dev_places, args.seed, args.workers)
