"""Fetch a tiny, clearly labelled real GSV smoke subset through public HTTP ranges.

The full ZIP download remains the source for the actual balanced experiment.
This only permits testing data decoding, backpropagation and GPU memory earlier.
"""
from __future__ import annotations
import argparse
import io
import json
from pathlib import Path
import re
import time
import zipfile
import requests

from download_gsv import URL, EXPECTED_BYTES
from prepare_gsv import balanced_take, extract_member, manifest_for, read_places


class HTTPRanges(io.RawIOBase):
    def __init__(self):
        super().__init__()
        self.position = 0
        self.size = EXPECTED_BYTES
        self.cache_start = 0
        self.cache = b""
        self.session = requests.Session()
        self.url = URL
        self.transferred = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=0):
        self.position = offset if whence == 0 else self.position + offset if whence == 1 else self.size + offset
        if self.position < 0:
            raise ValueError("Negative seek")
        return self.position

    def read(self, size=-1):
        if size < 0:
            size = self.size - self.position
        size = min(size, self.size - self.position)
        if size <= 0:
            return b""
        if self.cache_start <= self.position and self.position + size <= self.cache_start + len(self.cache):
            begin = self.position - self.cache_start
            result = self.cache[begin:begin+size]
            self.position += size
            return result
        start = self.position
        end = min(self.size - 1, start + max(size, 256 * 1024) - 1)
        for attempt in range(5):
            try:
                response = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}, timeout=(30, 120))
                response.raise_for_status()
                if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{self.size}":
                    raise ValueError("Server did not honor exact public archive byte range")
                payload = response.content
                if len(payload) != end - start + 1:
                    raise ValueError("Range response length mismatch")
                self.url = response.url  # Reuse normal public redirect, never print expiring URL.
                self.transferred += len(payload)
                self.cache_start, self.cache = start, payload
                self.position += size
                return payload[:size]
            except requests.exceptions.RequestException:
                if attempt == 4:
                    raise
                self.url = URL
                time.sleep(min(2 ** attempt, 10))


def main(output: Path, seed: int):
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    print("Reading official remote ZIP directory and CSVs via validated byte ranges...", flush=True)
    stream = HTTPRanges()
    with zipfile.ZipFile(stream) as archive:
        eligible, members, _ = read_places(archive)
        print(f"Verified real metadata: {len(eligible)} cities, {sum(map(len, eligible.values()))} places", flush=True)
        dev, remaining = balanced_take(eligible, 8, seed)
        train, _ = balanced_take(remaining, 8, seed + 1)
        for place in train + dev:
            place["captures"] = place["captures"][:4]
        selected = [capture["member"] for place in train + dev for capture in place["captures"]]
        for index, name in enumerate(selected, 1):
            extract_member(archive, members[name], output, name)
            if index % 8 == 0:
                print(f"Smoke images: {index}/{len(selected)} ({stream.transferred / 1e6:.1f} MB transferred)", flush=True)
    for split, places in (("train", train), ("dev", dev)):
        manifest = manifest_for(places, split, output, output / "REMOTE_PUBLIC_ARCHIVE", seed, {})
        manifest["purpose"] = "SMOKE TEST ONLY: 8 places x 4 views; not the scientific experiment"
        manifest["archive"] = URL
        manifest["remote_archive_bytes"] = EXPECTED_BYTES
        target = output / f"{split}_manifest.json"
        target.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(target, flush=True)


if __name__ == "__main__":
    import sys
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261012)
    args = parser.parse_args()
    main(args.output, args.seed)
