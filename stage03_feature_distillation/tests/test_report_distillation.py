"""Meaningful reporting checks: reject changed protocols and preserve paired deltas."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from report_distillation import (CONDITIONS, DEV_DATASET, OFFICIAL_SHA256, collect_runs,
                                 summarise, validate_selection)


@pytest.fixture
def selection():
    return {"selection_dataset": DEV_DATASET, "frozen_utc": "2026-10-12T12:00:00+00:00",
            "selected_lambda": .5,
            "candidates": [{"lambda": v, "eligible": True} for v in (.1, .5, 1.)]}


@pytest.fixture
def values():
    values = []
    for arm in ("augmented_ft", "distilled_ft"):
        for seed in (190223, 190224, 190225):
            config = {"variant": "extra", "seed": seed, "epochs": 3, "target_steps": 1500,
                      "initial_checkpoint_sha256": OFFICIAL_SHA256,
                      "run_kind": "controlled_fine_tuning", "optimizer": {"lr": .0003},
                      "manifest_sha256": "train_manifest", "augmentation": {"same": "bytes"},
                      "code_sha256": {"training.py": "implementation_depends_on_arm"}}
            if arm == "distilled_ft":
                config.update(run_kind="controlled_distillation", lambda_distill=.5,
                              teacher={"checkpoint_sha256": OFFICIAL_SHA256, "frozen": True},
                              distillation={"weight": .5, "name": "cosine_feature_distillation"})
            delta = (seed - 190223 + 1) if arm == "distilled_ft" else 0
            recalls = {c: {"R@1": 60. + delta, "R@5": 80. + delta, "R@10": 90. + delta} for c in CONDITIONS}
            recalls["clean"] = {"R@1": 80. - delta, "R@5": 85., "R@10": 95.}
            values.append({"name": arm, "training_seed": seed, "dataset": "SPEDTEST", "reference_count": 607,
                           "query_count": 607, "evaluation_manifest_sha256": "evaluation_manifest", "protocol": "fixed",
                           "reference_image_sha256": "refs", "query_image_sha256": "queries", "conditions": CONDITIONS,
                           "corruption_seed": 20261012, "precision": "float32", "interpolation": "bilinear",
                           "input_size": [320, 320], "torch": "same", "torchvision": "same", "gallery_corrupted": False,
                           "training_config": config, "selection_sha256": "selection_hash", "recall_percent": recalls,
                           "source_sha256": {"src/model.py": "model", "corruption.py": "corruption"},
                           "drop_from_clean_pp": {"wrong": 99}, "macro_corrupted_recall_percent": {"wrong": 99}})
    return values


def write_runs(tmp_path, values):
    paths = []
    for idx, value in enumerate(values):
        path = tmp_path / f"metrics_{idx}.json"
        path.write_text(json.dumps(value), encoding="utf-8")
        paths.append(path)
    return paths


def test_paired_summary_and_negative_clean_change(tmp_path, values, selection):
    runs = collect_runs(write_runs(tmp_path, values), selection, "selection_hash")
    summary = summarise(runs, selection)
    delta = summary["comparisons"]["distilled_minus_augmented_pp"]
    assert delta["occlusion_50"]["R@1"] == {"mean": 2., "sample_std": 1.}
    assert delta["clean"]["R@1"] == {"mean": -2., "sample_std": 1.}
    assert summary["arms"]["distilled_ft"]["conditions"]["occlusion_50"]["R@1"]["mean_drop_from_clean_pp"] == 16.
    assert summary["comparisons"]["macro_corrupted_difference_pp"]["R@1"] == {"mean": 2., "sample_std": 1.}
    assert summary["compute_budget"]["distillation_unique_training_steps_excluding_control_audit"] == 7500


@pytest.mark.parametrize("field,value", [("evaluation_manifest_sha256", "other"), ("precision", "float16"),
                                         ("reference_count", 606), ("conditions", {"clean": {}})])
def test_reject_evaluation_protocol_mismatch(tmp_path, values, selection, field, value):
    values[-1][field] = value
    with pytest.raises(ValueError, match="differ"):
        collect_runs(write_runs(tmp_path, values), selection, "selection_hash")


def test_reject_unpaired_seeds(tmp_path, values, selection):
    values[-1]["training_seed"] = 99
    values[-1]["training_config"]["seed"] = 99
    with pytest.raises(ValueError, match="same three"):
        collect_runs(write_runs(tmp_path, values), selection, "selection_hash")


def test_reject_duplicate_evaluation(tmp_path, values, selection):
    values[-1] = copy.deepcopy(values[-2])
    with pytest.raises(ValueError, match="Duplicate"):
        collect_runs(write_runs(tmp_path, values), selection, "selection_hash")


def test_reject_extra_training_change(tmp_path, values, selection):
    values[-1]["training_config"]["optimizer"]["lr"] = .001
    with pytest.raises(ValueError, match="Training configurations differ"):
        collect_runs(write_runs(tmp_path, values), selection, "selection_hash")


def test_reject_lambda_mismatch(tmp_path, values, selection):
    values[-1]["training_config"]["lambda_distill"] = 1.
    with pytest.raises(ValueError, match="lambda differs"):
        collect_runs(write_runs(tmp_path, values), selection, "selection_hash")


def test_reject_teacher_training(tmp_path, values, selection):
    values[-1]["training_config"]["teacher"]["frozen"] = False
    with pytest.raises(ValueError, match="Teacher must remain frozen"):
        collect_runs(write_runs(tmp_path, values), selection, "selection_hash")


def test_reject_modified_selection(tmp_path, values, selection):
    values[-1]["selection_sha256"] = "a_later_decision"
    with pytest.raises(ValueError, match="exact frozen selection"):
        collect_runs(write_runs(tmp_path, values), selection, "selection_hash")


def test_reject_changed_common_evaluator_source(tmp_path, values, selection):
    values[-1]["source_sha256"]["corruption.py"] = "new_code"
    with pytest.raises(ValueError, match="source code differs"):
        collect_runs(write_runs(tmp_path, values), selection, "selection_hash")


def test_reject_using_sped_for_lambda_selection(selection):
    selection["selection_dataset"] = "SPEDTEST"
    with pytest.raises(ValueError, match="GSV continuation-dev"):
        validate_selection(selection)


def test_reject_unregistered_lambda(selection):
    selection["selected_lambda"] = 2.
    with pytest.raises(ValueError, match="not evaluated"):
        validate_selection(selection)
