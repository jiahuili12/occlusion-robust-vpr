import copy
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prepare_dev import build_protocol, sha256, validate_protocol, write_json
from evaluate_dev import (CONDITIONS, OFFICIAL_SHA256, cache_is_valid,
                          recall_at_k, retrieve, validate_checkpoint_metadata)


@pytest.fixture
def manifests(tmp_path):
    places = []
    for i in range(3):
        captures = []
        for year, pano in [(2016, "early"), (2020, "z_latest"), (2020, "a_latest")]:
            path = tmp_path / f"place{i}_{pano}.jpg"
            path.write_bytes(f"image-{i}-{pano}".encode())
            captures.append(dict(year=year, month=6, panoid=f"{i}_{pano}",
                                 image=str(path), member=path.name, latitude=50.+i, longitude=0.))
        places.append(dict(place_key=f"Test:{i}", city="Test", captures=captures,
                           images=[c["image"] for c in captures]))
    dev, train = tmp_path / "dev.json", tmp_path / "train.json"
    write_json(dev, dict(split="dev", places=places))
    write_json(train, dict(split="train", places=[]))
    return dev, train


def test_chronological_pairs_and_deterministic_order(manifests):
    dev, train = manifests
    first = build_protocol(dev, train, 3)
    second = build_protocol(dev, train, 3)
    assert first == second
    assert first["positives"] == [[0], [1], [2]]
    assert all(r["year"] == 2016 for r in first["references"])
    assert all(q["year"] == 2020 and q["panoid"].endswith("a_latest") for q in first["queries"])
    assert not {r["path"] for r in first["references"]} & {q["path"] for q in first["queries"]}
    validate_protocol(first)


def test_manifest_order_does_not_change_selected_images(manifests):
    dev, train = manifests
    before = build_protocol(dev, train, 3)
    data = json.loads(dev.read_text(encoding="utf-8"))
    data["places"].reverse()
    for place in data["places"]:
        place["captures"].reverse()
        place["images"].reverse()
    write_json(dev, data)
    after = build_protocol(dev, train, 3)
    for key in ("references", "queries", "positives"):
        assert before[key] == after[key]


@pytest.mark.parametrize("overlap", ["place", "panorama", "image"])
def test_train_overlap_rejected(manifests, overlap):
    dev, train = manifests
    place = copy.deepcopy(json.loads(dev.read_text(encoding="utf-8"))["places"][0])
    if overlap != "place":
        place["place_key"] = "Other:999"
    if overlap == "panorama":
        place["images"] = ["other.jpg"]
    if overlap == "image":
        place["captures"] = []
    write_json(train, dict(split="train", places=[place]))
    with pytest.raises(ValueError, match="overlap"):
        build_protocol(dev, train, 3)


def test_same_month_rejected(manifests):
    dev, train = manifests
    data = json.loads(dev.read_text(encoding="utf-8"))
    for capture in data["places"][0]["captures"]:
        capture["year"] = 2020
    write_json(dev, data)
    with pytest.raises(ValueError, match="cross-month"):
        build_protocol(dev, train, 3)


def test_changed_image_and_changed_source_rejected(manifests):
    dev, train = manifests
    protocol = build_protocol(dev, train, 3)
    path = Path(protocol["queries"][0]["path"])
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="image changed"):
        validate_protocol(protocol)
    write_json(train, dict(split="train", places=[], changed=True))
    with pytest.raises(ValueError, match="manifest changed"):
        validate_protocol(protocol, check_images=False)


def test_ground_truth_and_chronology_tampering_rejected(manifests):
    protocol = build_protocol(*manifests, 3)
    protocol["positives"][0] = [1]
    with pytest.raises(ValueError, match="ground truth"):
        validate_protocol(protocol)
    protocol["positives"][0] = [0]
    protocol["queries"][0]["year"] = 2015
    with pytest.raises(ValueError, match="chronological"):
        validate_protocol(protocol)


def test_retrieval_recall_has_expected_semantics():
    references = np.eye(10, dtype=np.float32)
    queries = np.array([references[0], references[2]])
    predictions, _ = retrieve(queries, references, device="cpu")
    metrics, hits = recall_at_k(predictions, [[0], [1]])
    assert metrics["R@1"] == 50.
    assert metrics["R@10"] == 100.
    assert hits[1].tolist() == [True, False]


def payload():
    config = dict(run_kind="controlled_distillation", variant="extra", target_steps=1500,
                  initial_checkpoint_sha256=OFFICIAL_SHA256, seed=190223, lambda_distill=.5,
                  teacher=dict(checkpoint_sha256=OFFICIAL_SHA256))
    digest = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return dict(config=config, config_sha256=digest, progress=dict(completed=True, global_step=1500))


def test_valid_complete_distillation_metadata():
    assert validate_checkpoint_metadata(payload(), "irrelevant", "distilled_ft", 190223)["lambda_distill"] == .5


def test_smoke_incomplete_and_wrong_seed_rejected():
    checkpoint = payload()
    checkpoint["progress"]["global_step"] = 10
    with pytest.raises(ValueError, match="endpoints"):
        validate_checkpoint_metadata(checkpoint, "irrelevant", "distilled_ft", 190223)
    with pytest.raises(ValueError, match="seed"):
        validate_checkpoint_metadata(payload(), "irrelevant", "distilled_ft", 190224)
    checkpoint = payload()
    checkpoint["config"]["run_kind"] = "smoke_test"
    with pytest.raises(ValueError, match="requested development arm"):
        validate_checkpoint_metadata(checkpoint, "irrelevant", "distilled_ft", 190223)


def test_cache_checks_predictions_metrics_and_protocol_signature(tmp_path):
    signature = dict(protocol_sha256="one", reference_count=10, query_count=2)
    write_json(tmp_path / "evaluation_manifest.json", dict(protocol_sha256="one"))
    with (tmp_path / "predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=["condition", "query_index", "hit_at_1", "hit_at_5", "hit_at_10"])
        writer.writeheader()
        for condition in CONDITIONS:
            for i in range(2):
                writer.writerow(dict(condition=condition, query_index=i, hit_at_1=i, hit_at_5=1, hit_at_10=1))
    result = dict(cache_signature=signature, completed=True, reference_count=10, query_count=2,
                  evaluation_manifest_sha256=sha256(tmp_path / "evaluation_manifest.json"),
                  predictions_sha256=sha256(tmp_path / "predictions.csv"), primary_dev_score=50.,
                  recall_percent={c: {"R@1": 50., "R@5": 100., "R@10": 100.} for c in CONDITIONS})
    write_json(tmp_path / "metrics.json", result)
    assert cache_is_valid(tmp_path, signature)
    assert not cache_is_valid(tmp_path, dict(signature, protocol_sha256="changed"))
    result["recall_percent"]["clean"]["R@1"] = 100.
    write_json(tmp_path / "metrics.json", result)
    assert not cache_is_valid(tmp_path, signature)
