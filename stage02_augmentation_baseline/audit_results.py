"""Independently audit completed Stage 2 artifacts; no model inference/training.

Recomputes every hit from the saved retrieval indices using only the Python
standard library, then recomputes means, sample standard deviations and deltas.
PyTorch is used only to read checkpoint metadata with weights_only=True.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics

SEEDS = (190223, 190224, 190225)
VARIANTS = {"original": "original_ft", "extra": "augmented_ft"}
CONDITIONS = ("clean", "occlusion_10", "occlusion_30", "occlusion_50", "blur_1", "blur_2", "blur_3",
              "brightness_050", "brightness_075", "brightness_125")
KS = (1, 5, 10)
N = 607
OFFICIAL_HASH = "97528606773e9920e93ca4d211daeabf1c7312480f38b45379ee5551a1b4dd24"


def require(condition, description):
    if not condition:
        raise ValueError(description)


def close(actual, expected, description):
    require(isinstance(actual, (int, float)) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=0., abs_tol=1e-9),
            f"{description}: saved={actual!r}, independently calculated={expected!r}")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def audit_training(folder, variant, seed):
    import torch
    summary, config = read_json(folder / "training_summary.json"), read_json(folder / "run_config.json")
    require(summary["completed"] is True and summary["status"] == "completed", f"Incomplete training: {folder}")
    require(summary["actual_steps"] == summary["target_steps"] == config["target_steps"] == 1500,
            f"Training budget differs from 1500 steps: {folder}")
    require(summary["seed"] == config["seed"] == seed and summary["variant"] == config["variant"] == variant,
            f"Training identity mismatch: {folder}")
    require(summary["run_kind"] == config["run_kind"] == "controlled_fine_tuning", f"Smoke result used: {folder}")
    require(config["epochs"] == 3 and config["steps_per_epoch"] == 500 and config["num_places"] == 4000,
            f"Unexpected training data/epoch budget: {folder}")
    digest = config_hash(config)
    require(summary["config_sha256"] == digest, f"Training config digest differs: {folder}")
    require(summary["manifest_sha256"] == config["manifest_sha256"] == sha256(config["manifest"]),
            f"Training manifest hash differs: {folder}")
    require(config["initial_checkpoint_sha256"] == OFFICIAL_HASH, f"Wrong initialization: {folder}")
    checkpoint = folder / "last.ckpt"
    require(Path(summary["last_checkpoint"]).resolve() == checkpoint.resolve(), f"Wrong checkpoint path: {folder}")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    require(payload["config_sha256"] == digest and payload["config"] == config, f"Checkpoint config differs: {folder}")
    require(payload["progress"]["completed"] is True and payload["progress"]["global_step"] == 1500,
            f"Checkpoint is not a completed endpoint: {folder}")
    del payload
    log = [json.loads(line) for line in (folder / "training.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    require([row["step"] for row in log] == list(range(1, 1501)), f"Training log missing/duplicate steps: {folder}")
    require(all(math.isfinite(row["loss"]) and row["loss"] >= 0 for row in log), f"Invalid training losses: {folder}")
    zero = sum(row["mined_positive_pairs"] == 0 or row["mined_negative_pairs"] == 0 for row in log)
    require(summary["zero_mined_steps"] == zero, f"Zero-pair diagnostic mismatch: {folder}")
    return config, {"variant": variant, "seed": seed, "steps": 1500, "checkpoint_sha256": sha256(checkpoint),
                    "config_sha256": digest, "zero_mined_steps": zero,
                    "mean_loss": statistics.mean(row["loss"] for row in log)}


def audit_evaluation(folder, expected_name, expected_seed, training_config=None, checkpoint_hash=None):
    metrics, manifest = read_json(folder / "metrics.json"), read_json(folder / "evaluation_manifest.json")
    require(metrics["name"] == expected_name and metrics["training_seed"] == expected_seed, f"Evaluation identity: {folder}")
    require(metrics["reference_count"] == metrics["query_count"] == N, f"Not full SPEDTEST: {folder}")
    require(metrics["dataset"] == manifest["dataset"] == "SPEDTEST", f"Wrong dataset: {folder}")
    require(metrics["gallery_corrupted"] is False, f"Reference gallery corrupted: {folder}")
    require(set(metrics["conditions"]) == set(metrics["recall_percent"]) == set(manifest["conditions"]) == set(CONDITIONS),
            f"Condition set differs: {folder}")
    require(metrics["evaluation_manifest_sha256"] == sha256(folder / "evaluation_manifest.json"), f"Evaluation manifest changed: {folder}")
    require(metrics["checkpoint_sha256"] == sha256(metrics["checkpoint"]), f"Evaluated checkpoint changed: {folder}")
    require(metrics["checkpoint_sha256"] == (checkpoint_hash or OFFICIAL_HASH), f"Wrong evaluation checkpoint: {folder}")
    require(metrics["training_config"] == training_config, f"Training/evaluation config mismatch: {folder}")
    for key, hash_key in (("references", "reference_image_sha256"), ("queries", "query_image_sha256")):
        require(len(manifest[key]) == N, f"Wrong image manifest length: {folder}/{key}")
        expected_hash = hashlib.sha256(json.dumps(manifest[key], sort_keys=True).encode()).hexdigest()
        require(metrics[hash_key] == expected_hash, f"Image fingerprint differs: {folder}/{key}")
        require(len({row["path"] for row in manifest[key]}) == N, f"Repeated image path: {folder}/{key}")
    require(manifest["positives"] == [[i] for i in range(N)], f"Unexpected official SPED correspondence: {folder}")
    require(all(len(manifest["conditions"][c]) == N for c in CONDITIONS), f"Missing corruption records: {folder}")
    totals = {condition: {k: 0 for k in KS} for condition in CONDITIONS}
    seen = set()
    with (folder / "predictions.csv").open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            condition, query = row["condition"], int(row["query_index"])
            require(condition in CONDITIONS and 0 <= query < N, f"Invalid query/condition: {folder}")
            require((condition, query) not in seen, f"Duplicate query row: {folder}, {condition}, {query}")
            seen.add((condition, query))
            require(row["query_path"] == manifest["queries"][query]["path"], f"Query ordering differs: {folder}")
            positive = json.loads(row["positive_reference_indices"])
            predictions = json.loads(row["top10_reference_indices"])
            distances = json.loads(row["top10_squared_l2"])
            require(positive == manifest["positives"][query], f"Ground truth differs: {folder}, query {query}")
            require(len(predictions) == len(set(predictions)) == len(distances) == 10 and
                    all(type(index) is int and 0 <= index < N for index in predictions), f"Invalid top10 list: {folder}")
            require(all(math.isfinite(d) and d >= -1e-6 for d in distances)
                    and all(a <= b + 1e-6 for a, b in zip(distances, distances[1:])), f"Invalid retrieval distances: {folder}")
            for k in KS:
                hit = int(any(index in positive for index in predictions[:k]))
                require(int(row[f"hit_at_{k}"]) == hit, f"Saved hit incorrect: {folder}, {condition}, q{query}, @{k}")
                totals[condition][k] += hit
    require(len(seen) == N * len(CONDITIONS), f"Missing prediction rows: {folder}")
    recalls = {condition: {f"R@{k}": count / N * 100 for k, count in counts.items()}
               for condition, counts in totals.items()}
    for condition in CONDITIONS:
        for k in KS:
            metric = f"R@{k}"
            close(metrics["correct_query_counts"][condition][metric], totals[condition][k], f"Correct count {folder}/{condition}/{metric}")
            close(metrics["recall_percent"][condition][metric], recalls[condition][metric], f"Recall {folder}/{condition}/{metric}")
            close(metrics["drop_from_clean_pp"][condition][metric], recalls["clean"][metric] - recalls[condition][metric],
                  f"Degradation {folder}/{condition}/{metric}")
    for k in KS:
        metric = f"R@{k}"
        close(metrics["macro_corrupted_recall_percent"][metric], statistics.mean(recalls[c][metric] for c in CONDITIONS if c != "clean"),
              f"Macro recall {folder}/{metric}")
    return metrics, recalls, {"name": expected_name, "seed": expected_seed, "rows_checked": len(seen),
                             "hit_values_checked": len(seen) * len(KS), "metrics_sha256": sha256(folder / "metrics.json"),
                             "predictions_sha256": sha256(folder / "predictions.csv")}


def audit(experiment):
    experiment = experiment.resolve()
    output = {"status": "passed", "experiment_dir": str(experiment), "training_runs": [], "evaluation_runs": []}
    configs, checkpoints = {}, {}
    for seed in SEEDS:
        for variant in VARIANTS:
            key = f"{variant}_seed{seed}"
            configs[key], record = audit_training(experiment / "training" / key, variant, seed)
            checkpoints[key] = record["checkpoint_sha256"]
            output["training_runs"].append(record)
    matched = [{k: v for k, v in config.items() if k not in {"variant", "seed"}} for config in configs.values()]
    require(all(config == matched[0] for config in matched), "Training arms differ beyond seed and variant")
    stage = experiment.parents[1]
    for name, digest in next(iter(configs.values()))["code_sha256"].items():
        require(sha256(stage / name) == digest, f"Training source changed: {name}")
    grouped, metrics_list = defaultdict(list), []
    for key, name, seed in [("official", "official", None)] + [
            (f"{variant}_seed{seed}", arm, seed) for seed in SEEDS for variant, arm in VARIANTS.items()]:
        metrics, recalls, record = audit_evaluation(experiment / "evaluations" / key, name, seed,
                                                   configs.get(key), checkpoints.get(key))
        grouped[name].append((seed, recalls))
        metrics_list.append(metrics)
        output["evaluation_runs"].append(record)
    for key in ("dataset", "protocol", "evaluation_manifest_sha256", "reference_image_sha256", "query_image_sha256",
                "precision", "interpolation", "input_size", "torch", "torchvision", "corruption_seed", "conditions", "source_sha256"):
        require(all(record[key] == metrics_list[0][key] for record in metrics_list), f"Evaluation protocol differs: {key}")
    for path, digest in metrics_list[0]["source_sha256"].items():
        require(sha256(path) == digest, f"Evaluation source changed: {path}")
    comparison = read_json(experiment / "comparison/comparison.json")
    require(set(comparison["arms"]) == set(grouped), "Comparison contains wrong arms")
    require(comparison["evaluation_manifest_sha256"] == metrics_list[0]["evaluation_manifest_sha256"], "Comparison protocol hash differs")
    means = {}
    for name, runs in grouped.items():
        saved = comparison["arms"][name]
        require(saved["run_count"] == len(runs) and set(saved["training_seeds"]) == {seed for seed, _ in runs}, f"Wrong run count/seeds: {name}")
        require(set(saved["conditions"]) == set(CONDITIONS), f"Missing comparison conditions: {name}")
        means[name] = {}
        for condition in CONDITIONS:
            means[name][condition] = {}
            for k in KS:
                metric = f"R@{k}"
                values = [recalls[condition][metric] for _, recalls in runs]
                mean = statistics.mean(values)
                means[name][condition][metric] = mean
                item = saved["conditions"][condition][metric]
                close(item["mean_percent"], mean, f"Comparison mean {name}/{condition}/{metric}")
                if len(values) > 1:
                    close(item["sample_std_pp"], statistics.stdev(values), f"Sample SD {name}/{condition}/{metric}")
                else:
                    require(item["sample_std_pp"] is None, "Official anchor incorrectly assigned a run-to-run SD")
                close(item["mean_drop_from_clean_pp"], statistics.mean(r["clean"][metric] - r[condition][metric] for _, r in runs),
                      f"Comparison degradation {name}/{condition}/{metric}")
    for target, baseline in (("original_ft", "official"), ("augmented_ft", "official"), ("augmented_ft", "original_ft")):
        saved = comparison["comparisons"][f"{target}_minus_{baseline}_pp"]
        for condition in CONDITIONS:
            for k in KS:
                metric = f"R@{k}"
                close(saved[condition][metric], means[target][condition][metric] - means[baseline][condition][metric],
                      f"Between-arm delta {target}/{baseline}/{condition}/{metric}")
    paired = comparison["comparisons"]["paired_training_seed_differences"]
    require(len(paired) == 3 and {x["seed"] for x in paired} == set(SEEDS), "Wrong paired seed differences")
    original, extra = dict(grouped["original_ft"]), dict(grouped["augmented_ft"])
    for item in paired:
        for condition in CONDITIONS:
            for k in KS:
                metric = f"R@{k}"
                close(item["differences_pp"][condition][metric], extra[item["seed"]][condition][metric] - original[item["seed"]][condition][metric],
                      f"Paired-seed delta {item['seed']}/{condition}/{metric}")
    output.update(total_prediction_rows_checked=7 * N * len(CONDITIONS), total_hit_values_checked=7 * N * len(CONDITIONS) * len(KS),
                  conditions=list(CONDITIONS), protocol_sha256=metrics_list[0]["evaluation_manifest_sha256"],
                  comparison_sha256=sha256(experiment / "comparison/comparison.json"), independently_recomputed_means=means,
                  limitations=["Audits saved indices and artifact consistency; does not independently rerun neural inference or retrieval.",
                               "Image fingerprints are checked against stored manifests; the raw image files are not rehashed by this audit."])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="audit.json path or an output directory")
    args = parser.parse_args()
    path = args.output if args.output.suffix.lower() == ".json" else args.output / "audit.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = audit(args.experiment_dir)
    except Exception as error:
        path.write_text(json.dumps({"status": "failed", "error_type": type(error).__name__, "message": str(error)}, indent=2), encoding="utf-8")
        raise
    result["audited_utc"] = datetime.now(timezone.utc).isoformat()
    result["audit_script_sha256"] = sha256(__file__)
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"PASS: 6 complete training runs, 42,490 prediction rows and 127,470 hit values independently checked. {path}")


if __name__ == "__main__":
    main()
