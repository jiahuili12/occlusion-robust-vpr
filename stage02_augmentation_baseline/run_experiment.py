"""Run the prescribed Stage 2 training/evaluation comparison, with safe resume.

Use the project's .venv Python. This command can download the 23.4 GB official
dataset when requested; it does not start Stage 3 or alter Stage 1 outputs.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import torch

from corruption import CONDITIONS
from train_state import config_digest

STAGE = Path(__file__).resolve().parent
STAGE1 = STAGE.parent / "stage01_mixvpr_reproduction"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_json(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    temporary.replace(path)


def acquire_run_lock(output):
    stream = (output / ".experiment.lock").open("a+b")
    if stream.tell() == 0:
        stream.write(b"0")
        stream.flush()
    stream.seek(0)
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise RuntimeError("This experiment is already running in another process") from None
    return stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=STAGE / "configs/experiment.json")
    parser.add_argument("--manifest", type=Path, default=STAGE / "data/gsv_subset/train_manifest.json")
    parser.add_argument("--output", type=Path, default=STAGE / "outputs/controlled_v1")
    parser.add_argument("--download", action="store_true", help="Download missing full official archive first")
    parser.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    # Closing the process/file releases the OS lock even after an interruption.
    run_lock = acquire_run_lock(args.output)
    recorded = args.output / "experiment_config.json"
    if recorded.exists() and json.loads(recorded.read_text(encoding="utf-8")) != config:
        raise ValueError("Output belongs to a different experiment configuration; choose a new output directory")
    save_json(recorded, config)

    def status(stage, **extra):
        save_json(args.output / "experiment_status.json", {
            "stage": stage, "updated_utc": datetime.now(timezone.utc).isoformat(), **extra})

    def command(script, *parts):
        values = [sys.executable, str(STAGE / script), *map(str, parts)]
        print("Running:", subprocess.list2cmdline(values), flush=True)
        subprocess.run(values, check=True, cwd=STAGE)

    def evaluate(checkpoint, name, output, seed=None):
        metrics = output / "metrics.json"
        if metrics.exists():
            record = json.loads(metrics.read_text(encoding="utf-8"))
            expected = (record["checkpoint_sha256"] == sha256(checkpoint)
                        and record["name"] == name
                        and record["training_seed"] == seed
                        and record["corruption_seed"] == config["evaluation_seed"])
            for source, digest in record["source_sha256"].items():
                expected = expected and Path(source).is_file() and sha256(source) == digest
            evaluation_manifest_path = output / "evaluation_manifest.json"
            expected = expected and evaluation_manifest_path.is_file() and sha256(evaluation_manifest_path) == record["evaluation_manifest_sha256"]
            if expected:
                manifest = json.loads(evaluation_manifest_path.read_text(encoding="utf-8"))
                data_root = STAGE1 / "data/SPEDTEST"
                for image in manifest["references"] + manifest["queries"]:
                    image_path = data_root / image["path"]
                    if not image_path.is_file() or sha256(image_path) != image["sha256"]:
                        expected = False
                        break
                expected = expected and set(record["recall_percent"]) == set(CONDITIONS) and record["conditions"] == CONDITIONS
                expected = expected and record["reference_count"] == 607 and record["query_count"] == 607
                with (output / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                expected = expected and len(rows) == 607 * len(CONDITIONS)
                expected = expected and {(r["condition"], int(r["query_index"])) for r in rows} == {
                    (condition, index) for condition in CONDITIONS for index in range(607)}
            if not expected:
                raise ValueError(f"Existing evaluation no longer matches checkpoint/source/config: {output}")
            print(f"Verified completed evaluation: {output}", flush=True)
            return
        options = ["--checkpoint", checkpoint, "--name", name, "--output", output,
                   "--seed", config["evaluation_seed"]]
        if seed is not None:
            options += ["--training-seed", seed]
        command("evaluate_robustness.py", *options)

    try:
        if not args.manifest.exists() and not args.evaluation_only:
            archive = STAGE / "downloads/gsv-cities.zip"
            if not archive.is_file():
                if not args.download:
                    raise FileNotFoundError("Training data are missing. Use --download to fetch the official archive and prepare the subset.")
                status("downloading_data")
                command("download_gsv.py", "--output", archive)
            status("preparing_data")
            command("prepare_gsv.py", "--archive", archive, "--output-data", args.manifest.parent,
                    "--train-places", config["train_places"], "--dev-places", config["dev_places"],
                    "--seed", config["split_seed"])
        manifest_hash = sha256(args.manifest)
        dataset_manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        if (len(dataset_manifest["places"]) != config["train_places"]
                or dataset_manifest.get("place_count") != config["train_places"]
                or dataset_manifest.get("seed") != config["split_seed"]
                or dataset_manifest.get("split") != "train"
                or dataset_manifest.get("dataset") != "GSV-Cities"):
            raise ValueError("Training manifest does not match prescribed dataset, split, size and seed")
        official = STAGE1 / "weights/mixvpr_resnet50_4096.ckpt"
        evaluation_roots = [args.output / "evaluations/official"]
        status("evaluating_official")
        evaluate(official, "official", evaluation_roots[0])

        for seed in config["training_seeds"]:
            for variant in config["training_variants"]:
                name = "original_ft" if variant == "original" else "augmented_ft"
                training = args.output / "training" / f"{variant}_seed{seed}"
                summary_path = training / "training_summary.json"
                checkpoint = training / "last.ckpt"
                completed = False
                if summary_path.exists():
                    summary = json.loads(summary_path.read_text(encoding="utf-8"))
                    completed = summary["completed"] and summary["run_kind"] == "controlled_fine_tuning"
                    run_config = json.loads((training / "run_config.json").read_text(encoding="utf-8"))
                    matches = (run_config["manifest_sha256"] == manifest_hash
                               and run_config["epochs"] == config["epochs"]
                               and run_config["places_per_batch"] == config["places_per_batch"]
                               and run_config["images_per_place"] == config["images_per_place"]
                               and run_config["workers"] == config["workers"]
                               and run_config["optimizer"]["lr"] == config["learning_rate"]
                               and run_config["variant"] == variant and run_config["seed"] == seed)
                    for source, digest in run_config["code_sha256"].items():
                        matches = matches and sha256(STAGE / source) == digest
                    for source, digest in run_config["model_source_sha256"].items():
                        matches = matches and sha256(STAGE1 / source) == digest
                    matches = matches and run_config["augmentation"] == json.loads((STAGE / "configs/augmentation.json").read_text(encoding="utf-8"))
                    expected_digest = config_digest(run_config)
                    matches = matches and summary["config_sha256"] == expected_digest
                    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                    matches = matches and payload["config_sha256"] == expected_digest and config_digest(payload["config"]) == expected_digest
                    expected_steps = config["epochs"] * (config["train_places"] // config["places_per_batch"])
                    matches = matches and run_config["target_steps"] == expected_steps
                    if completed:
                        matches = matches and payload["progress"]["completed"] and payload["progress"]["global_step"] == expected_steps
                        matches = matches and summary["actual_steps"] == expected_steps and summary["target_steps"] == expected_steps
                    del payload
                    if not matches:
                        raise ValueError(f"Existing training differs from the requested experiment: {training}")
                if not completed:
                    if args.evaluation_only:
                        raise ValueError(f"Requested evaluation before training finished: {training}")
                    status("training", variant=variant, seed=seed)
                    options = ["--manifest", args.manifest, "--variant", variant, "--output", training,
                               "--seed", seed, "--epochs", config["epochs"],
                               "--places-per-batch", config["places_per_batch"],
                               "--images-per-place", config["images_per_place"],
                               "--workers", config["workers"],
                               "--lr", config["learning_rate"], "--log-every", 50]
                    if checkpoint.exists():
                        options += ["--resume", checkpoint]
                    command("training.py", *options)
                evaluation = args.output / "evaluations" / f"{variant}_seed{seed}"
                status("evaluating_finetuned", variant=variant, seed=seed)
                evaluate(checkpoint, name, evaluation, seed)
                evaluation_roots.append(evaluation)
        status("creating_report")
        command("report_results.py", "--runs", *evaluation_roots, "--output", args.output / "comparison")
        status("completed", result=str(args.output / "comparison"))
        print(f"All Stage 2 runs completed: {args.output / 'comparison'}", flush=True)
    except BaseException as error:
        status("stopped_with_error", error_type=type(error).__name__, message=str(error))
        raise


if __name__ == "__main__":
    main()
