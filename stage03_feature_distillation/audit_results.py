"""Independently recompute saved retrieval metrics and audit Stage 3 provenance.

This is a CPU artifact audit. It does not run the network again and cannot prove
that a stored ranking is the exact nearest-neighbour ranking without descriptors.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics

import torch

STAGE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VPR_PROJECT_ROOT", STAGE.parent)).resolve()
STAGE2 = PROJECT / "stage02_augmentation_baseline"
CONDITIONS = ("clean", "occlusion_10", "occlusion_30", "occlusion_50", "blur_1", "blur_2", "blur_3",
              "brightness_050", "brightness_075", "brightness_125")
METRICS = ("R@1", "R@5", "R@10")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, label):
    require(isinstance(actual, (float, int)) and math.isfinite(actual) and
            math.isclose(actual, expected, rel_tol=0., abs_tol=1e-9),
            f"{label}: stored={actual!r}, recomputed={expected!r}")


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def check_source_hashes(mapping, relative_root=None):
    for source, expected in mapping.items():
        path = Path(source)
        if not path.is_absolute():
            require(relative_root is not None, f"Unexpected relative source: {source}")
            path = relative_root / path
        require(sha256(path) == expected, f"Source changed: {path}")


def audit_predictions(folder, expected_queries):
    """Recompute hits from ranking indices against manifest ground truth."""
    folder = Path(folder)
    metrics, manifest = read(folder / "metrics.json"), read(folder / "evaluation_manifest.json")
    require(metrics["query_count"] == expected_queries, f"Unexpected query count: {folder}")
    require(len(manifest["queries"]) == expected_queries, "Manifest query count differs")
    require(metrics["reference_count"] == len(manifest["references"]), "Manifest gallery count differs")
    require(sha256(folder / "evaluation_manifest.json") == metrics["evaluation_manifest_sha256"], "Manifest hash changed")
    require(set(metrics["recall_percent"]) == set(CONDITIONS), "Missing evaluation conditions")
    if "predictions_sha256" in metrics:
        require(sha256(folder / "predictions.csv") == metrics["predictions_sha256"], "Prediction hash changed")
    check_source_hashes(metrics["source_sha256"])
    require(sha256(metrics["checkpoint"]) == metrics["checkpoint_sha256"], "Evaluation checkpoint changed")
    with (folder / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(len(rows) == expected_queries * len(CONDITIONS), f"Incomplete prediction rows: {folder}")
    counts = {c: {m: 0 for m in METRICS} for c in CONDITIONS}
    seen = set()
    for row in rows:
        condition, query_index = row["condition"], int(row["query_index"])
        require(condition in CONDITIONS and 0 <= query_index < expected_queries, "Invalid query identity")
        require((condition, query_index) not in seen, "Duplicated query-condition row")
        seen.add((condition, query_index))
        ground_truth = manifest["positives"][query_index]
        require(ground_truth and all(type(i) is int and 0 <= i < metrics["reference_count"] for i in ground_truth),
                "Invalid manifest ground truth")
        require(json.loads(row["positive_reference_indices"]) == ground_truth, "CSV ground truth differs from manifest")
        record = manifest["queries"][query_index]
        require(row["query_path"] == record.get("member", record.get("path")), "Query path does not match manifest")
        ranking = json.loads(row["top10_reference_indices"])
        distances = json.loads(row["top10_squared_l2"])
        require(len(ranking) == 10 and len(set(ranking)) == 10 and
                all(type(i) is int and 0 <= i < metrics["reference_count"] for i in ranking), "Invalid top-10 indices")
        require(len(distances) == 10 and all(math.isfinite(v) and v >= -1e-5 for v in distances) and
                all(b >= a - 1e-6 for a, b in zip(distances, distances[1:])), "Invalid sorted retrieval distances")
        for k in (1, 5, 10):
            hit = int(bool(set(ranking[:k]) & set(ground_truth)))
            require(int(row[f"hit_at_{k}"]) == hit, "Stored hit does not match ranking and ground truth")
            counts[condition][f"R@{k}"] += hit
    recalls = {c: {m: n / expected_queries * 100 for m, n in values.items()} for c, values in counts.items()}
    for condition in CONDITIONS:
        for metric in METRICS:
            close(metrics["recall_percent"][condition][metric], recalls[condition][metric], f"{folder.name}/{condition}/{metric}")
            require(metrics["correct_query_counts"][condition][metric] == counts[condition][metric], "Hit count mismatch")
            close(metrics["drop_from_clean_pp"][condition][metric], recalls["clean"][metric] - recalls[condition][metric], "Drop mismatch")
    macro = {m: statistics.mean(recalls[c][m] for c in CONDITIONS if c != "clean") for m in METRICS}
    for metric in METRICS:
        close(metrics["macro_corrupted_recall_percent"][metric], macro[metric], "Macro mismatch")
    return {"folder": str(folder.resolve()), "metrics_sha256": sha256(folder / "metrics.json"),
            "predictions_sha256": sha256(folder / "predictions.csv"), "prediction_rows": len(rows),
            "recall_percent": recalls, "macro_corrupted_recall_percent": macro, "metrics": metrics}


def audit_training(checkpoint, expected_lambda=None):
    checkpoint = Path(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config, progress = payload["config"], payload["progress"]
    require(payload["config_sha256"] == config_hash(config), "Training config hash mismatch")
    require(progress["completed"] is True and progress["global_step"] == config["target_steps"] == 1500,
            f"Training endpoint incomplete: {checkpoint}")
    require(config["epochs"] == 3 and config["places_per_batch"] == 8 and config["images_per_place"] == 4,
            "Training budget changed")
    require(sha256(config["manifest"]) == config["manifest_sha256"], "Training manifest changed")
    check_source_hashes(config["code_sha256"], STAGE2)
    check_source_hashes(config["model_source_sha256"], PROJECT / "stage01_mixvpr_reproduction")
    summary = read(checkpoint.parent / "training_summary.json")
    require(summary["completed"] is True and summary["actual_steps"] == 1500 and
            summary["config_sha256"] == payload["config_sha256"], "Training summary differs")
    with (checkpoint.parent / "training.jsonl").open(encoding="utf-8") as stream:
        logs = [json.loads(line) for line in stream if line.strip()]
    require([row["step"] for row in logs] == list(range(1, 1501)), "Training log is incomplete or duplicated")
    require(all(math.isfinite(row["loss"]) for row in logs), "Nonfinite training loss")
    teacher_hash = None
    if expected_lambda is not None:
        require(config["lambda_distill"] == expected_lambda and config["run_kind"] == "controlled_distillation",
                "Unexpected distillation weight or run type")
        require(summary["lambda_distill"] == expected_lambda, "Summary lambda differs")
        if expected_lambda > 0:
            teacher_hash = summary["teacher_state_sha256_initial"]
            require(summary["teacher_unchanged"] is True and summary["teacher_forward_executed"] is True and
                    isinstance(teacher_hash, str) and len(teacher_hash) == 64 and
                    teacher_hash == summary["teacher_state_sha256_final"], "Teacher integrity check failed")
            for row in logs:
                close(row["weighted_distillation_loss"], expected_lambda * row["distillation_loss"], "Loss weight mismatch")
                # Loss uses float32 arithmetic; compare after allowing rounding.
                require(math.isclose(row["loss"], row["metric_loss"] + expected_lambda * row["distillation_loss"],
                                     rel_tol=2e-6, abs_tol=2e-7), "Total training loss does not match components")
        else:
            require(summary["teacher_forward_executed"] is False, "Lambda-zero unexpectedly ran teacher")
    else:
        require(config["run_kind"] == "controlled_fine_tuning" and config["variant"] == "extra", "Wrong baseline arm")
    return {"checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256(checkpoint),
            "seed": config["seed"], "lambda_distill": expected_lambda, "steps": 1500,
            "teacher_state_sha256": teacher_hash, "config_sha256": payload["config_sha256"]}


def matching_states(left_path, right_path):
    left = torch.load(left_path, map_location="cpu", weights_only=True)["state_dict"]
    right = torch.load(right_path, map_location="cpu", weights_only=True)["state_dict"]
    require(set(left) == set(right), "Model state keys differ")
    differences = [key for key in left if not torch.equal(left[key], right[key])]
    require(not differences, f"Model state differs: {differences[:5]}")
    return len(left)


def verify_aggregates(runs, comparison):
    groups = {arm: sorted([r for r in runs if r["metrics"]["name"] == arm], key=lambda r: r["metrics"]["training_seed"])
              for arm in ("augmented_ft", "distilled_ft")}
    require(all(len(g) == 3 for g in groups.values()), "Expected three runs per arm")
    seed_lists = [[r["metrics"]["training_seed"] for r in g] for g in groups.values()]
    require(seed_lists[0] == seed_lists[1] == [190223, 190224, 190225], "Final seed mismatch")
    for arm, members in groups.items():
        for condition in CONDITIONS:
            for metric in METRICS:
                values = [r["recall_percent"][condition][metric] for r in members]
                drops = [r["recall_percent"]["clean"][metric] - r["recall_percent"][condition][metric] for r in members]
                stored = comparison["arms"][arm]["conditions"][condition][metric]
                for key, expected in (("mean_percent", statistics.mean(values)), ("sample_std_pp", statistics.stdev(values)),
                                      ("mean_drop_from_clean_pp", statistics.mean(drops)), ("drop_sample_std_pp", statistics.stdev(drops))):
                    close(stored[key], expected, f"Comparison {arm}/{condition}/{metric}/{key}")
        for metric in METRICS:
            values = [r["macro_corrupted_recall_percent"][metric] for r in members]
            stored = comparison["arms"][arm]["macro_corrupted_recall_percent"][metric]
            close(stored["mean_percent"], statistics.mean(values), "Arm macro mean")
            close(stored["sample_std_pp"], statistics.stdev(values), "Arm macro SD")
    stored_pairs = comparison["comparisons"]["paired_training_seed_differences"]
    for pair_index, (base, student) in enumerate(zip(groups["augmented_ft"], groups["distilled_ft"])):
        stored = stored_pairs[pair_index]
        require(stored["seed"] == base["metrics"]["training_seed"], "Paired seed order differs")
        for condition in CONDITIONS:
            for metric in METRICS:
                delta = student["recall_percent"][condition][metric] - base["recall_percent"][condition][metric]
                drop_delta = ((base["recall_percent"]["clean"][metric] - base["recall_percent"][condition][metric]) -
                              (student["recall_percent"]["clean"][metric] - student["recall_percent"][condition][metric]))
                close(stored["differences_pp"][condition][metric], delta, "Paired difference")
                close(stored["drop_reduction_pp"][condition][metric], drop_delta, "Paired drop reduction")
        for metric in METRICS:
            close(stored["macro_corrupted_difference_pp"][metric], student["macro_corrupted_recall_percent"][metric] -
                  base["macro_corrupted_recall_percent"][metric], "Paired macro difference")
    for condition in CONDITIONS:
        for metric in METRICS:
            differences = [s["recall_percent"][condition][metric] - b["recall_percent"][condition][metric]
                           for b, s in zip(groups["augmented_ft"], groups["distilled_ft"])]
            stored = comparison["comparisons"]["distilled_minus_augmented_pp"][condition][metric]
            close(stored["mean"], statistics.mean(differences), "Mean paired difference")
            close(stored["sample_std"], statistics.stdev(differences), "SD paired difference")
    for metric in METRICS:
        differences = [s["macro_corrupted_recall_percent"][metric] - b["macro_corrupted_recall_percent"][metric]
                       for b, s in zip(groups["augmented_ft"], groups["distilled_ft"])]
        stored = comparison["comparisons"]["macro_corrupted_difference_pp"][metric]
        close(stored["mean"], statistics.mean(differences), "Mean macro difference")
        close(stored["sample_std"], statistics.stdev(differences), "SD macro difference")


def audit(experiment):
    experiment = Path(experiment).resolve()
    config = read(experiment / "experiment_config.json")
    selection = read(experiment / "selection.json")
    selection_hash = sha256(experiment / "selection.json")
    require(selection["config_sha256"] == sha256(experiment / "experiment_config.json"), "Selection config changed")
    require(selection["dev_protocol_sha256"] == sha256(STAGE / "data/dev_protocol.json"), "Selection protocol changed")
    protocol = read(STAGE / "data/dev_protocol.json")
    require(all(protocol[key] == 0 for key in ("training_place_overlap", "training_image_overlap", "training_panorama_overlap")),
            "Development overlap audit failed")
    for split in ("train", "dev"):
        require(sha256(protocol[f"source_{split}_manifest"]) == protocol[f"source_{split}_manifest_sha256"], "Data source changed")
    baseline_record = selection["baseline_dev"]
    dev_baseline = audit_predictions(Path(baseline_record["metrics_path"]).parent, 500)
    require(dev_baseline["metrics_sha256"] == baseline_record["metrics_sha256"], "Locked dev baseline changed")
    floor = dev_baseline["recall_percent"]["clean"]["R@1"] - config["selection"]["clean_floor_pp_below_augmented_baseline"]
    close(selection["clean_floor_percent"], floor, "Selection clean floor")
    dev_runs, candidates, trainings = [dev_baseline], [], {}
    selected_time = datetime.fromisoformat(selection["frozen_utc"])
    require({r["lambda"] for r in selection["candidates"]} == set(config["lambda_candidates"]), "Candidate grid differs")
    for record in selection["candidates"]:
        result = audit_predictions(Path(record["metrics_path"]).parent, 500)
        require(result["metrics_sha256"] == record["metrics_sha256"], "Locked dev candidate metrics changed")
        require(sha256(record["checkpoint"]) == record["checkpoint_sha256"], "Locked candidate checkpoint changed")
        require(datetime.fromisoformat(result["metrics"]["created_utc"]) <= selected_time, "Development evaluation began after selection")
        clean, score = result["recall_percent"]["clean"]["R@1"], result["macro_corrupted_recall_percent"]["R@1"]
        close(record["clean_recall_percent"], clean, "Candidate clean score")
        close(record["macro_corrupted_recall_percent"], score, "Candidate corruption score")
        require(record["eligible"] == (clean >= floor), "Candidate eligibility differs")
        candidates.append({"lambda": record["lambda"], "clean": clean, "score": score, "eligible": clean >= floor})
        dev_runs.append(result)
        trainings[record["checkpoint"]] = audit_training(record["checkpoint"], record["lambda"])
    eligible = [c for c in candidates if c["eligible"]]
    chosen = (sorted(eligible, key=lambda c: (-c["score"], c["lambda"]))[0] if eligible else
              sorted(candidates, key=lambda c: (-c["clean"], -c["score"], c["lambda"]))[0])
    require(chosen["lambda"] == selection["selected_lambda"] and selection["constraint_satisfied"] == bool(eligible),
            "Selection does not follow prespecified rule")
    final_records = read(experiment / "final_runs.json")
    require(sorted(r["seed"] for r in final_records) == config["training_seeds"], "Final seeds differ")
    final_results = []
    for record in final_records:
        result = audit_predictions(record["evaluation"], 607)
        require(result["metrics"]["selection_sha256"] == selection_hash, "SPED selection hash changed")
        require(datetime.fromisoformat(result["metrics"]["created_utc"]) >= selected_time, "SPED evaluated before selection freeze")
        require(result["metrics"]["training_seed"] == record["seed"], "Final run seed mismatch")
        trainings[record["checkpoint"]] = audit_training(record["checkpoint"], selection["selected_lambda"])
        require(result["metrics"]["checkpoint_sha256"] == trainings[record["checkpoint"]]["checkpoint_sha256"], "Final checkpoint mismatch")
        final_results.append(result)
        base_folder = STAGE2 / "outputs/controlled_v1/evaluations" / f"extra_seed{record['seed']}"
        baseline = audit_predictions(base_folder, 607)
        baseline_checkpoint = baseline["metrics"]["checkpoint"]
        trainings[baseline_checkpoint] = audit_training(baseline_checkpoint)
        final_results.append(baseline)
    teacher_hashes = {r["teacher_state_sha256"] for r in trainings.values() if r["lambda_distill"] is not None}
    require(len(teacher_hashes) == 1 and None not in teacher_hashes, "Teacher differs across positive-lambda runs")
    comparison = read(experiment / "comparison/comparison.json")
    require(comparison["selection_sha256"] == selection_hash, "Comparison refers to different selection")
    expected_sources = {str(Path(r["folder"]) / "metrics.json"): r["metrics_sha256"] for r in final_results}
    actual_sources = {r["path"]: r["sha256"] for r in comparison["source_metrics"]}
    require({str(Path(k).resolve()).casefold(): v for k, v in actual_sources.items()} ==
            {str(Path(k).resolve()).casefold(): v for k, v in expected_sources.items()}, "Comparison source metrics differ")
    require(len({r["metrics"]["evaluation_manifest_sha256"] for r in final_results}) == 1, "Final evaluation protocols differ")
    verify_aggregates(final_results, comparison)
    zero_path = experiment / "checks/lambda_zero/last.ckpt"
    zero_check = read(experiment / "checks/lambda_zero_equivalence.json")
    require(zero_check["status"] == "passed" and zero_check["steps"] == 1500, "Lambda-zero audit missing")
    base_zero = STAGE2 / "outputs/controlled_v1/training" / f"extra_seed{config['tuning_seed']}" / "last.ckpt"
    require(sha256(zero_path) == zero_check["stage3_checkpoint_sha256"] and
            sha256(base_zero) == zero_check["stage2_checkpoint_sha256"], "Lambda-zero comparison source changed")
    zero = audit_training(zero_path, 0.)
    zero["exact_equal_state_tensors"] = matching_states(zero_path, base_zero)
    deployment = read(experiment / "deployment/manifest.json")
    export_path = experiment / "deployment/student.ckpt"
    require(sha256(export_path) == deployment["student_checkpoint_sha256"], "Export changed")
    selected_run = next(r for r in final_records if r["seed"] == config["deployment_seed"])
    require(config["deployment_seed"] == 190223 and Path(deployment["source_checkpoint"]) == Path(selected_run["checkpoint"]), "Deployment seed selection differs")
    require(deployment["teacher_required_at_inference"] is False and deployment["optimizer_in_export"] is False, "Invalid deployment metadata")
    export = torch.load(export_path, map_location="cpu", weights_only=True)
    require(set(export) == {"state_dict", "architecture", "seed", "lambda_distill", "selection_sha256"}, "Export contains unexpected state")
    require(export["seed"] == config["deployment_seed"] and export["lambda_distill"] == selection["selected_lambda"] and
            export["selection_sha256"] == selection_hash, "Export provenance differs")
    del export
    export_tensors = matching_states(export_path, selected_run["checkpoint"])
    for result in dev_runs + final_results:
        result.pop("metrics")
    return {"status": "passed", "audited_utc": datetime.now(timezone.utc).isoformat(),
            "scope": "CPU artifact audit; hits independently reconstructed from stored top-10 indices and manifest ground truth; no network inference rerun or descriptor-level nearest-neighbour recomputation.",
            "experiment_dir": str(experiment), "audit_source_sha256": sha256(Path(__file__)),
            "development_evaluations": dev_runs, "final_evaluations": final_results,
            "prediction_rows_recomputed": sum(r["prediction_rows"] for r in dev_runs + final_results),
            "training_runs": list(trainings.values()), "selection_recomputed": chosen,
            "selection_precedes_all_stage3_sped_evaluations": True,
            "comparison_mean_sd_paired_differences_recomputed": True,
            "lambda_zero_full_budget": zero, "export_equal_state_tensors": export_tensors,
            "teacher_required_for_export": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = audit(args.experiment_dir)
    except Exception as error:
        result = {"status": "failed", "error_type": type(error).__name__, "message": str(error)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
        raise
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "prediction_rows_recomputed": result["prediction_rows_recomputed"],
                      "selected_lambda": result["selection_recomputed"]["lambda"], "output": str(args.output)}))


if __name__ == "__main__":
    main()
