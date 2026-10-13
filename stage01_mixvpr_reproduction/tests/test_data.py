from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.data import load_msls, load_sped, validate_official_protocol


def image(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), "red").save(path)


def test_sped_uses_names_not_incidental_directory_iteration_order(tmp_path):
    for name in ["002.jpg", "001.jpg"]:
        image(tmp_path / "ref" / name)
        image(tmp_path / "query" / name)
    benchmark = load_sped(tmp_path)
    assert [p.name for p in benchmark.queries] == ["001.jpg", "002.jpg"]
    assert benchmark.positives == [[0], [1]]


def test_msls_filters_queries_using_official_qidx(tmp_path):
    meta = tmp_path / "metadata"
    meta.mkdir()
    np.save(meta / "msls_val_dbImages.npy", np.array(["ref/a.jpg", "ref/b.jpg"]))
    np.save(meta / "msls_val_qImages.npy", np.array(["query/unused.jpg", "query/b.jpg"]))
    np.save(meta / "msls_val_qIdx.npy", np.array([1]))
    positives = np.empty(1, dtype=object)
    positives[0] = np.array([1])
    np.save(meta / "msls_val_pIdx.npy", positives)
    for path in ["ref/a.jpg", "ref/b.jpg", "query/b.jpg"]:
        image(tmp_path / path)
    benchmark = load_msls(tmp_path, meta)
    assert benchmark.queries == [tmp_path / "query/b.jpg"]
    assert benchmark.positives == [[1]]


def test_sped_fails_for_missing_match(tmp_path):
    image(tmp_path / "ref/a.jpg")
    image(tmp_path / "query/b.jpg")
    with pytest.raises(ValueError, match="no matching reference"):
        load_sped(tmp_path)


def test_paired_subset_cannot_be_reported_as_official_sped(tmp_path):
    image(tmp_path / "ref/0000000.jpg")
    image(tmp_path / "query/0000000.jpg")
    with pytest.raises(ValueError, match="Incomplete official benchmark"):
        validate_official_protocol(load_sped(tmp_path))
