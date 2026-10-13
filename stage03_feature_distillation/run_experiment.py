"""Run dev-only distillation selection, three-seed evaluation and student export."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch

os.environ.setdefault("PYTHONIOENCODING", "utf-8")

STAGE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VPR_PROJECT_ROOT", STAGE.parent)).resolve()
STAGE2 = PROJECT / "stage02_augmentation_baseline"
sys.path.insert(0, str(STAGE2))
from train_state import sha256, config_digest


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def lock_output(output):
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
        raise RuntimeError("Another process is running this experiment") from None
    return stream


def lambda_tag(value):
    return format(value, "g").replace(".", "p")


def choose_candidate(candidates):
    eligible = [row for row in candidates if row["eligible"]]
    if eligible:
        return sorted(eligible, key=lambda row: (-row["macro_corrupted_recall_percent"], row["lambda"]))[0], True
    # Prespecified diagnostic fallback; never claim the clean constraint passed.
    return sorted(candidates, key=lambda row: (-row["clean_recall_percent"],
                  -row["macro_corrupted_recall_percent"], row["lambda"]))[0], False


def verify_zero_equivalence(stage3_checkpoint, stage2_checkpoint, output):
    zero = torch.load(stage3_checkpoint, map_location="cpu", weights_only=True)
    base = torch.load(stage2_checkpoint, map_location="cpu", weights_only=True)
    if zero["config"]["lambda_distill"] != 0 or zero["progress"]["global_step"] != 1500:
        raise ValueError("Invalid lambda-zero endpoint")
    a, b = zero["state_dict"], base["state_dict"]
    if set(a) != set(b):
        raise ValueError("Lambda-zero model keys differ from Stage 2")
    differences = [name for name in a if not torch.equal(a[name], b[name])]
    result = {"status": "passed" if not differences else "failed", "steps": 1500,
              "seed": zero["config"]["seed"], "state_tensors": len(a),
              "different_tensors": differences,
              "stage3_checkpoint_sha256": sha256(stage3_checkpoint),
              "stage2_checkpoint_sha256": sha256(stage2_checkpoint),
              "verified_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "Exact equality of every student parameter and buffer after the complete matched training budget."}
    write(output, result)
    if differences:
        raise ValueError(f"Lambda-zero baseline diverged in {len(differences)} tensors; fix before tuning")
    print(f"Lambda=0 exact endpoint match: {len(a)} tensors", flush=True)


def check_training(folder, config, seed, weight, manifest):
    path = folder / "last.ckpt"
    if not path.is_file():
        return False
    payload = torch.load(path, map_location="cpu", weights_only=True)
    saved = payload["config"]
    if payload["config_sha256"] != config_digest(saved):
        raise ValueError(f"Corrupt training configuration: {folder}")
    expected = {
        "run_kind": "controlled_distillation", "seed": seed, "variant": "extra",
        "lambda_distill": weight, "epochs": config["epochs"],
        "places_per_batch": config["places_per_batch"], "images_per_place": config["images_per_place"],
        "num_places": config["train_places"], "workers": config["workers"],
        "target_steps": config["epochs"] * (config["train_places"] // config["places_per_batch"]),
        "manifest_sha256": sha256(manifest),
    }
    if any(saved.get(key) != value for key, value in expected.items()):
        raise ValueError(f"Training no longer matches requested budget/data: {folder}")
    if saved["optimizer"]["lr"] != config["learning_rate"] or saved["schedule"]["warmup_steps"] != config["warmup_steps"]:
        raise ValueError(f"Training optimizer/schedule mismatch: {folder}")
    if saved["augmentation"] != read(STAGE2 / "configs/augmentation.json"):
        raise ValueError("Stage 2 augmentation has changed")
    for source, digest in saved["code_sha256"].items():
        source_path = Path(source)
        if not source_path.is_absolute():
            candidates = [STAGE / source, PROJECT / source, STAGE2 / source]
            source_path = next((p for p in candidates if p.is_file()), source_path)
        if not source_path.is_file() or sha256(source_path) != digest:
            raise ValueError(f"Training source changed: {source}")
    for source, digest in saved.get("model_source_sha256", {}).items():
        source_path = Path(source)
        if not source_path.is_absolute():
            source_path = PROJECT / "stage01_mixvpr_reproduction" / source
        if sha256(source_path) != digest:
            raise ValueError(f"Model source changed: {source}")
    completed = payload["progress"]["completed"]
    if completed:
        summary = read(folder / "training_summary.json")
        if payload["progress"]["global_step"] != expected["target_steps"] or not summary["completed"]:
            raise ValueError(f"Incomplete final training artifact: {folder}")
    return completed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=STAGE / "configs/experiment.json")
    parser.add_argument("--output", type=Path, default=STAGE / "outputs/c2c_v1")
    parser.add_argument("--evaluation-only", action="store_true")
    args = parser.parse_args()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    output_lock = lock_output(args.output)
    config = read(args.config)
    config_path = args.output / "experiment_config.json"
    if config_path.is_file() and read(config_path) != config:
        raise ValueError("Output directory belongs to a different experiment")
    if not config_path.exists():
        write(config_path, config)
    manifest = STAGE2 / "data/gsv_subset/train_manifest.json"
    protocol = STAGE / "data/dev_protocol.json"
    stage2_runs = STAGE2 / "outputs/controlled_v1"
    selection_path = args.output / "selection.json"

    def status(stage, **data):
        write(args.output / "experiment_status.json", {"stage": stage,
              "updated_utc": datetime.now(timezone.utc).isoformat(), **data})

    def command(script, *parts):
        values = [sys.executable, str(STAGE / script), *map(str, parts)]
        print("Running:", subprocess.list2cmdline(values), flush=True)
        subprocess.run(values, check=True, cwd=STAGE)

    def train(folder, seed, weight):
        if check_training(folder, config, seed, weight, manifest):
            print(f"Verified completed training: {folder}", flush=True)
            return folder / "last.ckpt"
        if args.evaluation_only:
            raise ValueError(f"Training is not complete: {folder}")
        status("training", seed=seed, lambda_distill=weight, output=str(folder))
        parts = ["--manifest", manifest, "--output", folder, "--seed", seed, "--lambda-distill", weight,
                 "--epochs", config["epochs"], "--places-per-batch", config["places_per_batch"],
                 "--images-per-place", config["images_per_place"], "--workers", config["workers"],
                 "--lr", config["learning_rate"], "--warmup-steps", config["warmup_steps"], "--log-every", 100]
        if (folder / "last.ckpt").is_file():
            parts += ["--resume", folder / "last.ckpt"]
        command("train_distillation.py", *parts)
        if not check_training(folder, config, seed, weight, manifest):
            raise RuntimeError("Training did not reach its endpoint")
        return folder / "last.ckpt"

    def dev(checkpoint, name, folder, seed):
        status("dev_evaluation", name=name, seed=seed)
        command("evaluate_dev.py", "--protocol", protocol, "--checkpoint", checkpoint, "--name", name,
                "--training-seed", seed, "--output", folder, "--seed", config["evaluation_seed"])
        return read(folder / "metrics.json")

    try:
        status("preparing_dev")
        command("prepare_dev.py", "--output", protocol)
        status("checking_lambda_zero")
        baseline_ckpt = stage2_runs / "training" / f"extra_seed{config['tuning_seed']}" / "last.ckpt"
        zero_checkpoint = train(args.output / "checks/lambda_zero", config["tuning_seed"], 0.)
        verify_zero_equivalence(zero_checkpoint, baseline_ckpt, args.output / "checks/lambda_zero_equivalence.json")
        if not selection_path.exists():
            if args.evaluation_only:
                raise ValueError("No completed dev selection; run the full experiment first")
            baseline_folder = args.output / "dev/augmented_baseline"
            baseline = dev(baseline_ckpt, "augmented_ft", baseline_folder, config["tuning_seed"])
            baseline_clean = baseline["recall_percent"]["clean"]["R@1"]
            floor = baseline_clean - config["selection"]["clean_floor_pp_below_augmented_baseline"]
            candidates = []
            for weight in config["lambda_candidates"]:
                tag = f"lambda_{lambda_tag(weight)}_seed{config['tuning_seed']}"
                checkpoint = train(args.output / "tuning" / tag, config["tuning_seed"], weight)
                folder = args.output / "dev" / tag
                metrics = dev(checkpoint, "distilled_ft", folder, config["tuning_seed"])
                clean, score = metrics["recall_percent"]["clean"]["R@1"], metrics["macro_corrupted_recall_percent"]["R@1"]
                candidates.append({"lambda": weight, "eligible": clean >= floor,
                                   "clean_recall_percent": clean, "macro_corrupted_recall_percent": score,
                                   "metrics_path": str(folder / "metrics.json"), "metrics_sha256": sha256(folder / "metrics.json"),
                                   "checkpoint": str(checkpoint), "checkpoint_sha256": sha256(checkpoint)})
            chosen, satisfied = choose_candidate(candidates)
            decision = {"selected_lambda": chosen["lambda"], "constraint_satisfied": satisfied,
                        "selection_dataset": "GSV-Cities-continuation-dev-cross-date",
                        "frozen_utc": datetime.now(timezone.utc).isoformat(),
                        "criterion": config["selection"], "clean_floor_percent": floor,
                        "config_sha256": sha256(config_path), "dev_protocol_sha256": sha256(protocol),
                        "baseline_dev": {"metrics_path": str(baseline_folder / "metrics.json"),
                                         "metrics_sha256": sha256(baseline_folder / "metrics.json"),
                                         "clean_recall_percent": baseline_clean,
                                         "macro_corrupted_recall_percent": baseline["macro_corrupted_recall_percent"]["R@1"]},
                        "candidates": candidates,
                        "tuning_compute": {"candidate_runs": len(candidates), "steps_each": 1500, "seed": config["tuning_seed"]},
                        "test_boundary": "Stage3 SPED evaluation occurs only after this decision; known Stage2 SPED scores are not used in the selection rule."}
            write(selection_path, decision)
            print(f"Frozen dev selection: lambda={chosen['lambda']}, clean constraint satisfied={satisfied}", flush=True)
        selection = read(selection_path)
        if selection["config_sha256"] != sha256(config_path) or selection["dev_protocol_sha256"] != sha256(protocol):
            raise ValueError("Locked selection no longer matches protocol/configuration")
        for record in [selection["baseline_dev"], *selection["candidates"]]:
            if sha256(record["metrics_path"]) != record["metrics_sha256"]:
                raise ValueError("Dev result changed after selection was locked")
            if "checkpoint" in record and sha256(record["checkpoint"]) != record["checkpoint_sha256"]:
                raise ValueError("Candidate weights changed after selection was locked")
        selected_weight = selection["selected_lambda"]
        runs = []
        for seed in config["training_seeds"]:
            tag = f"lambda_{lambda_tag(selected_weight)}_seed{seed}"
            folder = args.output / ("tuning" if seed == config["tuning_seed"] else "training") / tag
            checkpoint = train(folder, seed, selected_weight)
            evaluation = args.output / "evaluations" / f"distilled_seed{seed}"
            metrics_path = evaluation / "metrics.json"
            status("sped_evaluation", seed=seed)
            if metrics_path.exists():
                record = read(metrics_path)
                if record["checkpoint_sha256"] != sha256(checkpoint) or record["selection_sha256"] != sha256(selection_path):
                    raise ValueError("Existing SPED result no longer matches checkpoint/selection")
                for source, digest in record["source_sha256"].items():
                    if sha256(source) != digest:
                        raise ValueError(f"Evaluation source changed: {source}")
                if sha256(evaluation / "evaluation_manifest.json") != record["evaluation_manifest_sha256"]:
                    raise ValueError("Fixed SPED evaluation manifest changed")
                if sha256(evaluation / "predictions.csv") != record["predictions_sha256"]:
                    raise ValueError("SPED predictions changed")
                with (evaluation / "predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
                    rows = list(csv.DictReader(stream))
                if len(rows) != 6070 or {(row["condition"], int(row["query_index"])) for row in rows} != {
                        (condition, index) for condition in record["conditions"] for index in range(607)}:
                    raise ValueError("SPED prediction rows incomplete or duplicated")
                sped_manifest = read(evaluation / "evaluation_manifest.json")
                for image in sped_manifest["references"] + sped_manifest["queries"]:
                    image_path = PROJECT / "stage01_mixvpr_reproduction/data/SPEDTEST" / image["path"]
                    if sha256(image_path) != image["sha256"]:
                        raise ValueError("SPED image changed since evaluation")
                print(f"Verified completed SPED evaluation: {evaluation}", flush=True)
            else:
                command("evaluate_sped.py", "--checkpoint", checkpoint, "--name", "distilled_ft",
                        "--training-seed", seed, "--selection", selection_path, "--output", evaluation,
                        "--seed", config["evaluation_seed"])
            runs.append({"seed": seed, "checkpoint": str(checkpoint), "evaluation": str(evaluation)})
        write(args.output / "final_runs.json", runs)
        baselines = [stage2_runs / "evaluations" / f"extra_seed{seed}" for seed in config["training_seeds"]]
        status("creating_report")
        command("report_distillation.py", "--runs", *baselines, *(row["evaluation"] for row in runs),
                "--selection", selection_path, "--output", args.output / "comparison")
        deployment_run = next(row for row in runs if row["seed"] == config["deployment_seed"])
        payload = torch.load(deployment_run["checkpoint"], map_location="cpu", weights_only=True)
        deployment_dir = args.output / "deployment"
        deployment_dir.mkdir(exist_ok=True)
        torch.save({"state_dict": payload["state_dict"], "architecture": "ResNet50+MixVPR4096",
                    "seed": config["deployment_seed"], "lambda_distill": selected_weight,
                    "selection_sha256": sha256(selection_path)}, deployment_dir / "student.ckpt")
        write(deployment_dir / "manifest.json", {"student_checkpoint_sha256": sha256(deployment_dir / "student.ckpt"),
              "source_checkpoint": deployment_run["checkpoint"], "source_checkpoint_sha256": sha256(deployment_run["checkpoint"]),
              "seed_selection": "prespecified tuning/deployment seed; not selected from SPED performance",
              "teacher_required_at_inference": False, "optimizer_in_export": False,
              "reference_gallery": "Must be encoded with this same student checkpoint."})
        status("completed", result=str(args.output / "comparison"), selected_lambda=selected_weight)
        print(f"Stage 3 complete: {args.output / 'comparison/report.html'}", flush=True)
    except BaseException as error:
        status("stopped_with_error", error_type=type(error).__name__, message=str(error))
        raise


if __name__ == "__main__":
    main()
