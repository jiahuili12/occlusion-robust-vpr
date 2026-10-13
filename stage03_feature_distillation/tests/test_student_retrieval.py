import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from student_retrieval import descriptors, gallery_paths


def test_gallery_recurses_and_sorts_only_images(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    paths = [tmp_path / "B.JPG", tmp_path / "a.png", nested / "c.jpeg"]
    for path in paths:
        Image.new("RGB", (8, 8), "red").save(path)
    (tmp_path / "metadata.json").write_text("{}", encoding="utf-8")
    found = gallery_paths(tmp_path)
    assert found == [paths[1].resolve(), paths[0].resolve(), paths[2].resolve()]


def test_empty_gallery_rejected(tmp_path):
    with pytest.raises(ValueError, match="no supported images"):
        gallery_paths(tmp_path)


class UnitDescriptor(torch.nn.Module):
    def forward(self, images):
        result = torch.zeros((len(images), 4096), device=images.device)
        result[:, 0] = 1
        return result


def test_student_descriptor_path_without_teacher(tmp_path):
    path = tmp_path / "query.png"
    Image.new("RGB", (30, 20), "blue").save(path)
    feature = descriptors(UnitDescriptor(), [path], "cpu")
    assert feature.shape == (1, 4096)
    assert np.allclose(np.linalg.norm(feature, axis=1), 1)


def test_unnormalized_descriptors_rejected(tmp_path):
    path = tmp_path / "query.png"
    Image.new("RGB", (30, 20), "blue").save(path)

    class InvalidDescriptor(UnitDescriptor):
        def forward(self, images):
            return super().forward(images) * 2

    with pytest.raises(RuntimeError, match="non-unit-norm"):
        descriptors(InvalidDescriptor(), [path], "cpu")
