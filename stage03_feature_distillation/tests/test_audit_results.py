import csv
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_results import CONDITIONS, METRICS, audit_predictions, sha256


def make_fixture(tmp_path):
    source = tmp_path / "source.py"
    source.write_text("x = 1\n")
    checkpoint = tmp_path / "placeholder.ckpt"
    checkpoint.write_bytes(b"only a source-hash fixture, not a model")
    manifest = {"queries": [{"path": "q0.jpg"}, {"path": "q1.jpg"}],
                "references": [{"path": f"r{i}.jpg"} for i in range(10)], "positives": [[0], [1]]}
    (tmp_path / "evaluation_manifest.json").write_text(json.dumps(manifest))
    recalls = {c: {"R@1": 50., "R@5": 100., "R@10": 100.} for c in CONDITIONS}
    metrics = {"query_count": 2, "reference_count": 10, "recall_percent": recalls,
               "correct_query_counts": {c: {"R@1": 1, "R@5": 2, "R@10": 2} for c in CONDITIONS},
               "drop_from_clean_pp": {c: {m: 0. for m in METRICS} for c in CONDITIONS},
               "macro_corrupted_recall_percent": recalls["clean"],
               "evaluation_manifest_sha256": sha256(tmp_path / "evaluation_manifest.json"),
               "source_sha256": {str(source): sha256(source)},
               "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)}
    rows = []
    for condition in CONDITIONS:
        for i in range(2):
            rows.append({"condition": condition, "query_index": i, "query_path": f"q{i}.jpg",
                         "hit_at_1": 1 if i == 0 else 0, "hit_at_5": 1, "hit_at_10": 1,
                         "positive_reference_indices": json.dumps([i]),
                         "top10_reference_indices": json.dumps(list(range(10))),
                         "top10_squared_l2": json.dumps([x / 10 for x in range(10)])})
    write_rows(tmp_path, rows)
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    return rows, metrics


def write_rows(path, rows):
    with (path / "predictions.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def test_independent_index_recomputation(tmp_path):
    make_fixture(tmp_path)
    result = audit_predictions(tmp_path, 2)
    assert result["prediction_rows"] == 20
    assert result["recall_percent"]["clean"]["R@1"] == 50.


def test_detect_forged_hit_even_if_metrics_unchanged(tmp_path):
    rows, _ = make_fixture(tmp_path)
    rows[0]["hit_at_1"] = 0
    write_rows(tmp_path, rows)
    with pytest.raises(ValueError, match="Stored hit"):
        audit_predictions(tmp_path, 2)


def test_detect_ground_truth_substitution(tmp_path):
    rows, _ = make_fixture(tmp_path)
    rows[1]["positive_reference_indices"] = "[0]"
    write_rows(tmp_path, rows)
    with pytest.raises(ValueError, match="ground truth differs"):
        audit_predictions(tmp_path, 2)


def test_detect_duplicate_query_with_full_row_count(tmp_path):
    rows, _ = make_fixture(tmp_path)
    rows[1] = dict(rows[0])
    write_rows(tmp_path, rows)
    with pytest.raises(ValueError, match="Duplicated query"):
        audit_predictions(tmp_path, 2)


def test_detect_wrong_aggregate(tmp_path):
    _, metrics = make_fixture(tmp_path)
    metrics["recall_percent"]["blur_2"]["R@1"] = 49.
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(ValueError, match="recomputed"):
        audit_predictions(tmp_path, 2)
