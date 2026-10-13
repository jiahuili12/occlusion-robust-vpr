import numpy as np
import pytest

from src.metrics import recall_at_k, retrieve


def test_exact_retrieval_matches_independent_numpy_distances():
    rng = np.random.default_rng(15)
    references = rng.normal(size=(37, 12)).astype(np.float32)
    queries = rng.normal(size=(9, 12)).astype(np.float32)
    actual, distances = retrieve(queries, references, top_k=10, batch_size=2)
    expected_distances = ((queries[:, None] - references[None]) ** 2).sum(2)
    expected = np.argsort(expected_distances, axis=1, kind="stable")[:, :10]
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_allclose(distances, np.take_along_axis(expected_distances, expected, 1), atol=1e-5)


def test_recall_counts_queries_with_any_positive_not_number_of_positive_images():
    predictions = np.array([[4, 2, 1], [0, 1, 2], [3, 0, 2]])
    metrics, hits = recall_at_k(predictions, [[2, 4], [2], [1]], ks=(1, 3))
    assert metrics["R@1"] == pytest.approx(100 / 3)
    assert metrics["R@3"] == pytest.approx(200 / 3)
    assert hits[1].tolist() == [True, False, False]


def test_invalid_rank_is_not_silently_reported():
    with pytest.raises(ValueError):
        recall_at_k(np.array([[1, 2]]), [[1]], ks=(5,))
