"""Explicit image ordering and ground-truth mappings for reproduction."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


@dataclass
class Benchmark:
    name: str
    root: Path
    references: list[Path]
    queries: list[Path]
    positives: list[list[int]]
    protocol: str

    def validate(self):
        if not self.references or not self.queries:
            raise ValueError("Empty reference/query set")
        if len(self.positives) != len(self.queries):
            raise ValueError("Ground truth/query count mismatch")
        if len(set(self.references)) != len(self.references) or len(set(self.queries)) != len(self.queries):
            raise ValueError("Duplicate image paths")
        if set(self.references) & set(self.queries):
            raise ValueError("Reference and query files overlap")
        for row in self.positives:
            if not row or any(i < 0 or i >= len(self.references) for i in row):
                raise ValueError("Missing or out-of-range positives")
        missing = [str(p) for p in self.references + self.queries if not p.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing {len(missing)} benchmark images, e.g. {missing[:3]}")
        return self


def load_sped(root: Path) -> Benchmark:
    if (root / "SPEDTEST").is_dir():
        root = root / "SPEDTEST"
    refs = sorted((root / "ref").glob("*.jpg"))
    queries = sorted((root / "query").glob("*.jpg"))
    lookup = {p.name: i for i, p in enumerate(refs)}
    if any(p.name not in lookup for p in queries):
        raise ValueError("SPED query filename has no matching reference")
    return Benchmark(
        "SPEDTEST", root, refs, queries, [[lookup[p.name]] for p in queries],
        "Official SPEDTEST reference/query pairs; identical filename identifies the same camera/place. "
        "One positive per query, full reference gallery, no training on this benchmark.",
    ).validate()


def load_msls(root: Path, metadata: Path) -> Benchmark:
    refs = np.load(metadata / "msls_val_dbImages.npy", allow_pickle=False)
    queries = np.load(metadata / "msls_val_qImages.npy", allow_pickle=False)
    query_indices = np.load(metadata / "msls_val_qIdx.npy", allow_pickle=False)
    # This ragged object array is part of the pinned, reviewed upstream repo.
    positives = np.load(metadata / "msls_val_pIdx.npy", allow_pickle=True)
    if len(query_indices) != len(positives):
        raise ValueError("MSLS qIdx/pIdx length mismatch")
    return Benchmark(
        "MSLS-val", root, [root / str(p) for p in refs],
        [root / str(queries[i]) for i in query_indices],
        [list(map(int, row)) for row in positives],
        "Pinned MixVPR MSLS-val ordering and positive sets; qImages is filtered with qIdx. "
        "Full 18,871-reference gallery and 740 evaluable queries expected.",
    ).validate()


def validate_official_protocol(benchmark: Benchmark):
    expected = {"SPEDTEST": (607, 607), "MSLS-val": (18871, 740)}
    counts = len(benchmark.references), len(benchmark.queries)
    if benchmark.name not in expected or counts != expected[benchmark.name]:
        raise ValueError(f"Incomplete official benchmark: {benchmark.name} has {counts}; expected {expected.get(benchmark.name)}")
    if benchmark.name == "SPEDTEST":
        names = [f"{i:07d}.jpg" for i in range(607)]
        if [p.name for p in benchmark.references] != names or [p.name for p in benchmark.queries] != names:
            raise ValueError("SPEDTEST filenames differ from the official ordered pairs")
        ground_truth_file = benchmark.root / "ground_truth_new.npy"
        truth = np.load(ground_truth_file, allow_pickle=True)
        if truth.shape != (607, 2) or any(int(row[0]) != i or list(row[1]) != [i] for i, row in enumerate(truth)):
            raise ValueError("SPEDTEST archive ground truth differs from the documented matching pairs")
    return benchmark


class ImageDataset(Dataset):
    def __init__(self, paths, transform):
        self.paths, self.transform = paths, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, index
