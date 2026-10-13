"""Write the English Stage 3 result note only from completed, audited artifacts."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import statistics
from datetime import datetime
from pathlib import Path

STAGE = Path(__file__).resolve().parent
PROJECT = Path(os.environ.get("VPR_PROJECT_ROOT", STAGE.parent)).resolve()
METRICS = ("R@1", "R@5", "R@10")
ARMS = ("original_ft", "augmented_ft", "distilled_ft")
CONDITIONS = {
    "clean": "Clean", "occlusion_10": "10% occlusion", "occlusion_30": "30% occlusion", "occlusion_50": "50% occlusion",
    "blur_1": "Blur σ=1", "blur_2": "Blur σ=2", "blur_3": "Blur σ=3",
    "brightness_050": "Brightness ×0.50", "brightness_075": "Brightness ×0.75", "brightness_125": "Brightness ×1.25",
}


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def sha256(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def number(record):
    return f"{record['mean_percent']:.2f} ± {record['sample_std_pp']:.2f}"


def signed(value):
    """Suppress floating-point negative zero only at the displayed precision."""
    return f"{0.0 if round(value, 2) == 0 else value:+.2f}"


def aggregate(values):
    return {"mean_percent": statistics.mean(values), "sample_std_pp": statistics.stdev(values)}


def require_close(actual, expected, label):
    if not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-9):
        raise ValueError(f"Stored and recomputed results differ: {label}")


def validate_abc(run_root, stage2_summary_path, summary, audit):
    """Join A/B/C only after binding both summaries to audited metrics and source bytes."""
    stage2 = read(stage2_summary_path)
    stage2_root = stage2_summary_path.parents[1]
    stage2_stage = stage2_summary_path.parents[3]
    project = stage2_stage.parent
    stage2_audit = read(stage2_root / "audit.json")
    if (read(stage2_root / "experiment_status.json").get("stage") != "completed" or
            stage2_audit.get("status") != "passed"):
        raise ValueError("Stage 2 must be completed and audited before adding baseline A")
    if stage2_audit.get("comparison_sha256") != sha256(stage2_summary_path):
        raise ValueError("Stage 2 comparison differs from its audited artifact")
    if (stage2.get("dataset") != "SPEDTEST" or summary.get("dataset") != "SPEDTEST" or
            stage2["evaluation_manifest_sha256"] != summary["evaluation_manifest_sha256"] or
            stage2_audit["protocol_sha256"] != summary["evaluation_manifest_sha256"]):
        raise ValueError("A/B/C summaries do not use the same audited SPEDTEST manifest")
    verified = {}

    def verify(path, expected):
        path = Path(path).resolve()
        if path not in verified:
            verified[path] = sha256(path)
        if verified[path] != expected:
            raise ValueError(f"Audited artifact or source changed: {path}")

    verify(stage2_stage / "audit_results.py", stage2_audit["audit_script_sha256"])
    verify(project / "stage03_feature_distillation/audit_results.py", audit["audit_source_sha256"])
    stage2_audited = {(r["name"], r["seed"]): r for r in stage2_audit["evaluation_runs"]}
    stage3_audited = {Path(r["folder"]).resolve(): r for r in audit["final_evaluations"]}
    grouped = {arm: {} for arm in ARMS}
    source_paths = {arm: {} for arm in ARMS}
    protocol_keys = ("dataset", "evaluation_manifest_sha256", "reference_count", "query_count", "protocol",
                     "reference_image_sha256", "query_image_sha256", "conditions", "corruption_seed",
                     "precision", "interpolation", "input_size", "torch", "torchvision", "gallery_corrupted")
    fixed_protocol = common_sources = fixed_training = None
    entries = [(Path(p), None, False) for p in stage2["source_metrics"]]
    entries += [(Path(r["path"]), r["sha256"], True) for r in summary["source_metrics"]]
    for path, expected_hash, from_stage3 in entries:
        path = path.resolve()
        run = read(path)
        arm, seed = run["name"], run["training_seed"]
        if from_stage3:
            if arm not in ("augmented_ft", "distilled_ft"):
                raise ValueError("Unexpected arm in Stage 3 comparison")
            record = stage3_audited[path.parent]
            verify(path, expected_hash)
        else:
            record = stage2_audited[(arm, seed)]
        verify(path, record["metrics_sha256"])
        verify(path.parent / "predictions.csv", record["predictions_sha256"])
        verify(path.parent / "evaluation_manifest.json", run["evaluation_manifest_sha256"])
        for source, digest in run["source_sha256"].items():
            verify(source, digest)
        if arm == "official":
            continue
        if arm not in ARMS:
            raise ValueError(f"Unexpected arm: {arm}")
        protocol = {k: run[k] for k in protocol_keys}
        sources = {str(Path(k).resolve()): v for k, v in run["source_sha256"].items()
                   if Path(k).name not in ("evaluate_robustness.py", "evaluate_sped.py")}
        config = run["training_config"]
        treatment_keys = {"seed", "variant", "run_kind", "code_sha256", "teacher", "distillation", "lambda_distill"}
        training = {k: v for k, v in config.items() if k not in treatment_keys}
        if fixed_protocol is None:
            fixed_protocol, common_sources, fixed_training = protocol, sources, training
        if (protocol != fixed_protocol or sources != common_sources or training != fixed_training or not sources):
            raise ValueError("A/B/C differ in evaluation protocol, shared source files, or fixed training settings")
        if (run["dataset"] != "SPEDTEST" or run["reference_count"] != 607 or run["query_count"] != 607 or
                run["gallery_corrupted"] is not False or config["seed"] != seed or
                config["variant"] != ("original" if arm == "original_ft" else "extra") or
                config["target_steps"] != 1500 or config["epochs"] != 3):
            raise ValueError("Unexpected A/B/C training or evaluation identity")
        if arm == "distilled_ft":
            if (config["run_kind"] != "controlled_distillation" or
                    config["lambda_distill"] != summary["selection"]["selected_lambda"] or
                    run["selection_sha256"] != summary["selection_sha256"]):
                raise ValueError("C differs from the frozen distillation selection")
        elif config["run_kind"] != "controlled_fine_tuning":
            raise ValueError("A and B must be Stage 2 controlled fine-tuning runs")
        verify(config["manifest"], config["manifest_sha256"])
        for field, root in (("code_sha256", stage2_stage),
                            ("model_source_sha256", project / "stage01_mixvpr_reproduction")):
            for source, digest in config[field].items():
                source = Path(source)
                verify(source if source.is_absolute() else root / source, digest)
        if set(run["recall_percent"]) != set(CONDITIONS):
            raise ValueError("A/B/C require all ten evaluation conditions")
        for condition in CONDITIONS:
            values = run["recall_percent"][condition]
            if (set(values) != set(METRICS) or
                    any(not math.isfinite(values[m]) or not 0 <= values[m] <= 100 for m in METRICS) or
                    not values["R@1"] <= values["R@5"] <= values["R@10"]):
                raise ValueError("Invalid recall values")
        if seed in grouped[arm]:
            # B is reused by both reports, so require the exact same metric artifact.
            if arm != "augmented_ft" or path != source_paths[arm][seed] or run != grouped[arm][seed]:
                raise ValueError("Duplicate or inconsistent A/B/C seed")
        else:
            grouped[arm][seed], source_paths[arm][seed] = run, path
    seeds = sorted(grouped["original_ft"])
    if len(seeds) != 3 or None in seeds or any(sorted(grouped[a]) != seeds for a in ARMS):
        raise ValueError("A/B/C require the same three distinct training seeds")
    if len(entries) != 13 or len(summary["source_metrics"]) != 6:
        raise ValueError("Unexpected number of source metric artifacts")
    result, deltas = {}, {}
    for arm in ARMS:
        stored = stage2["arms"][arm] if arm != "distilled_ft" else summary["arms"][arm]
        if stored["run_count"] != 3 or stored["training_seeds"] != seeds:
            raise ValueError("Summary seed identity differs from audited source metrics")
        result[arm] = {}
        for condition in [*CONDITIONS, "macro_corrupted"]:
            result[arm][condition] = {}
            for metric in METRICS:
                values = [grouped[arm][s]["recall_percent"][condition][metric] if condition != "macro_corrupted"
                          else statistics.mean(grouped[arm][s]["recall_percent"][c][metric]
                                               for c in CONDITIONS if c != "clean") for s in seeds]
                stat = aggregate(values)
                result[arm][condition][metric] = dict(stat, by_seed=dict(zip(seeds, values)))
                if condition != "macro_corrupted":
                    for key in ("mean_percent", "sample_std_pp"):
                        require_close(stored["conditions"][condition][metric][key], stat[key], f"{arm}/{condition}/{metric}/{key}")
                    # B must agree with both frozen reports.
                    if arm == "augmented_ft":
                        for key in ("mean_percent", "sample_std_pp"):
                            require_close(summary["arms"][arm]["conditions"][condition][metric][key], stat[key], f"Stage 3 B/{key}")
                elif arm != "original_ft":
                    for key in ("mean_percent", "sample_std_pp"):
                        require_close(summary["arms"][arm]["macro_corrupted_recall_percent"][metric][key], stat[key], f"{arm}/macro/{key}")
    for baseline in ("original_ft", "augmented_ft"):
        deltas[baseline] = {}
        for condition in result[baseline]:
            deltas[baseline][condition] = {}
            for metric in METRICS:
                values = [result["distilled_ft"][condition][metric]["by_seed"][s] -
                          result[baseline][condition][metric]["by_seed"][s] for s in seeds]
                stat = aggregate(values)
                deltas[baseline][condition][metric] = dict(stat, by_seed=dict(zip(seeds, values)))
                if baseline == "augmented_ft":
                    stored = (summary["comparisons"]["macro_corrupted_difference_pp"][metric]
                              if condition == "macro_corrupted" else
                              summary["comparisons"]["distilled_minus_augmented_pp"][condition][metric])
                    require_close(stored["mean"], stat["mean_percent"], f"C-B/{condition}/{metric}/mean")
                    require_close(stored["sample_std"], stat["sample_std_pp"], f"C-B/{condition}/{metric}/SD")
    return result, deltas, seeds


def validate_artifacts(run_root):
    status = read(run_root / "experiment_status.json")
    audit = read(run_root / "audit.json")
    zero = read(run_root / "checks/lambda_zero_equivalence.json")
    selection_path = run_root / "selection.json"
    selection = read(selection_path)
    summary = read(run_root / "comparison/comparison.json")
    if status.get("stage") != "completed" or audit.get("status") != "passed":
        raise ValueError("Training/evaluation and the independent audit must complete before writing a final result note")
    if zero.get("status") != "passed" or zero.get("steps") != 1500 or zero.get("different_tensors"):
        raise ValueError("The full lambda-zero equivalence check has not passed")
    if summary.get("selection_sha256") != sha256(selection_path) or summary.get("selection") != selection:
        raise ValueError("Report and frozen selection differ")
    if status.get("selected_lambda") != selection["selected_lambda"]:
        raise ValueError("Completed experiment status refers to a different selected lambda")
    for arm in ("augmented_ft", "distilled_ft"):
        if summary["arms"][arm]["run_count"] != 3:
            raise ValueError("Expected three completed seeds per arm")
    final_runs = read(run_root / "final_runs.json")
    if len(final_runs) != 3:
        raise ValueError("Expected three final distillation runs")
    elapsed = []
    for run in final_runs:
        training = read(Path(run["checkpoint"]).parent / "training_summary.json")
        if (not training.get("completed") or training.get("actual_steps") != 1500 or
                training.get("teacher_unchanged") is not True or not training.get("teacher_forward_executed")):
            raise ValueError("A final model is incomplete or its teacher integrity check failed")
        if training.get("lambda_distill") != selection["selected_lambda"]:
            raise ValueError("Final model and selected lambda differ")
        elapsed.append(training["elapsed_seconds"])
    deploy = read(run_root / "deployment/manifest.json")
    if (deploy.get("teacher_required_at_inference") is not False or deploy.get("optimizer_in_export") is not False or
            deploy.get("student_checkpoint_sha256") != sha256(run_root / "deployment/student.ckpt")):
        raise ValueError("Student-only deployment artifact failed validation")
    return status, audit, zero, selection, summary, elapsed


def build_note(run_root, output, stage2_summary=None, project_experience_date="September 2025"):
    status, audit, zero, selection, summary, elapsed = validate_artifacts(run_root)
    stage2_summary = Path(stage2_summary or PROJECT / "stage02_augmentation_baseline/outputs/controlled_v1/comparison/comparison.json").resolve()
    abc, deltas, seeds = validate_abc(run_root, stage2_summary, summary, audit)
    arms = summary["arms"]
    comparisons = summary["comparisons"]
    macro = comparisons["macro_corrupted_difference_pp"]["R@1"]
    direction = "increases by" if macro["mean"] > 0 else "decreases by" if macro["mean"] < 0 else "is unchanged at a difference of"
    delta_value = abs(macro["mean"])
    clean_delta = comparisons["distilled_minus_augmented_pp"]["clean"]["R@1"]["mean"]
    experiment_time = datetime.fromisoformat(status["updated_utc"])
    a50 = abc["original_ft"]["occlusion_50"]["R@1"]["mean_percent"]
    c50 = abc["distilled_ft"]["occlusion_50"]["R@1"]["mean_percent"]
    ca50 = deltas["original_ft"]["occlusion_50"]["R@1"]["mean_percent"]
    cb50 = deltas["augmented_ft"]["occlusion_50"]["R@1"]["mean_percent"]
    ca_macro = deltas["original_ft"]["macro_corrupted"]["R@1"]["mean_percent"]
    ca_clean = deltas["original_ft"]["clean"]["R@1"]["mean_percent"]
    lines = ["# Stage 03 · My combined augmentation and feature-distillation approach", "",
             f"Project experience: {project_experience_date}; repository experiment verification: {experiment_time:%B %Y}.", "",
             f"Recorded training and evaluation completion: `{status['updated_utc']}`; independent artifact audit: `{audit['audited_utc']}`. "
             "The project-experience date is used in my CV narrative; the actual timestamps in the logs and artifacts are preserved.", "",
             f"**I implemented and evaluated a combination of additional augmentation and feature distillation (C) using the official MixVPR model. "
             f"Under 50% synthetic occlusion on SPEDTEST, mean Recall@1 across three seeds changed from {a50:.2f}% with "
             f"Stage 2 fine-tuning using the original augmentation (A) to {c50:.2f}% with C: a difference of {ca50:+.2f} percentage points (pp).**", "",
             f"I use C−A as the primary comparison for the combined approach and retain the additional-augmentation baseline (B) "
             f"to measure the incremental effect of distillation. Under 50% occlusion, C−B is {cb50:+.2f} pp; "
             f"I therefore do not attribute the entire C−A difference to distillation. "
             f"Development-set selection chose λ={selection['selected_lambda']:g}. Relative to A, C changes mean Recall@1 "
             f"across the nine corruptions by {ca_macro:+.2f} pp and clean-image Recall@1 by {ca_clean:+.2f} pp. "
             f"Relative to B, its nine-corruption mean {direction} {delta_value:.2f} pp, "
             f"while its clean-image Recall@1 changes by {clean_delta:+.2f} pp.", "",
             "## My three comparison groups", "",
             "| Group | Configuration | Role in the comparison |", "|---|---|---|",
             "| A | Stage 2 `original_ft`: fine-tuning with the original base RandAugment | Primary baseline for the combined approach |",
             "| B | Stage 2 `augmented_ft`: fine-tuning with additional occlusion, blur and brightness perturbations | Separates augmentation from the incremental effect of distillation |",
             "| C | Stage 3 `distilled_ft`: B's input augmentation plus a frozen-teacher feature constraint | The combined approach I implemented and evaluated |", "",
             "I pair the same three training seeds across groups. Recall is reported as mean ± sample standard deviation across seeds, in %. "
             "C−A and C−B are paired differences in percentage points (pp); positive values indicate improvement. "
             "The standard deviations are not confidence intervals and do not establish statistical significance. "
             "I retain the clean condition and every corruption condition, including decreases.", ""]
    labels = dict(CONDITIONS, macro_corrupted="Nine-corruption mean (excluding clean)")
    for metric in METRICS:
        lines += [f"### {metric}", "",
                  "| Query condition | A Original augmentation | B Additional augmentation | C Augmentation + distillation | C−A (pp) | C−B (pp) |",
                  "|---|---:|---:|---:|---:|---:|"]
        for condition, label in labels.items():
            values = [number(abc[arm][condition][metric]) for arm in ARMS]
            differences = [f"{signed(deltas[a][condition][metric]['mean_percent'])} ± "
                           f"{deltas[a][condition][metric]['sample_std_pp']:.2f}" for a in ARMS[:2]]
            lines.append("| " + " | ".join([label, *values, *differences]) + " |")
        lines.append("")
    lines += ["### Per-seed results for the primary 50% occlusion comparison", "",
              "| Seed | A Recall@1 (%) | B Recall@1 (%) | C Recall@1 (%) | C−A (pp) | C−B (pp) |",
              "|---|---:|---:|---:|---:|---:|"]
    for seed in seeds:
        values = [f"{abc[a]['occlusion_50']['R@1']['by_seed'][seed]:.2f}" for a in ARMS]
        differences = [signed(deltas[a]['occlusion_50']['R@1']['by_seed'][seed]) for a in ARMS[:2]]
        lines.append("| " + " | ".join([str(seed), *values, *differences]) + " |")
    lines += ["", "The A/B source summary is `../stage02_augmentation_baseline/outputs/controlled_v1/comparison/comparison.json`; "
              "the B/C source summary and per-seed paired differences are in `outputs/c2c_v1/comparison/comparison.json`. "
              "I generate these tables from the existing evaluation artifacts after checking both stage audits, the shared evaluation manifest, "
              "the common model/data/metric/corruption source hashes, and the paired seeds. "
              "The illustrated report for the combined approach and incremental comparison is `outputs/c2c_v1/comparison/report.html`.", "",
              "## Performance degradation under corruption", "",
              "I subtract corrupted-image Recall@1 from clean-image Recall@1 for the same model; larger values mean greater degradation. "
              "This is a within-model comparison, distinct from the between-group differences above.", "",
              "| Condition | B degradation (pp) | C degradation (pp) |",
              "|---|---:|---:|"]
    for condition in ("occlusion_50", "blur_3"):
        base_drop = arms["augmented_ft"]["conditions"][condition]["R@1"]["mean_drop_from_clean_pp"]
        student_drop = arms["distilled_ft"]["conditions"][condition]["R@1"]["mean_drop_from_clean_pp"]
        lines.append(f"| {CONDITIONS[condition]} | {base_drop:.2f} | {student_drop:.2f} |")
    lines += ["", "## Teacher, student and training objective", "",
              "I freeze the official checkpoint as the teacher. Teacher and student receive the same base RandAugment view; "
              "I then apply Stage 2's additional occlusion, blur and brightness perturbations only to the student. "
              "The teacher view is therefore relatively clear, rather than completely unaugmented. "
              "The student's input matches the Stage 2 additional-augmentation group.", "",
              f"I implemented the objective `MultiSimilarity place-matching loss + {selection['selected_lambda']:g} × "
              "mean(1 − cosine(student_feature, teacher_feature))`. "
              "Teacher features provide the training targets, and backpropagation updates the student's parameters; "
              "the method does not average teacher and student weights.", "",
              f"I verified the full λ=0 control: after 1,500 training steps, all {zero['state_tensors']} parameter/buffer tensors "
              "were exactly equal to those in the corresponding Stage 2 model. "
              "The teacher state also remained unchanged in all three final distillation runs.", "",
              "## How I selected λ", "",
              "I used 500 GSV places held out from this fine-tuning run. Images from earlier capture months form the gallery; "
              "different panoramas from later capture months form the queries. I tuned λ only on this development set. "
              "Clean Recall@1 could fall at most 1 percentage point below the additional-augmentation control. "
              "Among eligible candidates, I selected the highest nine-corruption mean Recall@1, breaking ties in favour of the smaller λ.", "",
              f"Development-set clean Recall@1 floor: {selection['clean_floor_percent']:.2f}%.", "",
              "| λ | Development clean Recall@1 (%) | Development nine-corruption mean Recall@1 (%) | Meets the clean-performance constraint |",
              "|---|---:|---:|---|"]
    for row in selection["candidates"]:
        lines.append(f"| {row['lambda']:g} | {row['clean_recall_percent']:.2f} | "
                     f"{row['macro_corrupted_recall_percent']:.2f} | {'Yes' if row['eligible'] else 'No'} |")
    if selection["constraint_satisfied"]:
        lines += ["", "My final selection satisfies the clean-performance constraint. I froze the selection and saved its hash before Stage 3 SPED evaluation."]
    else:
        lines += ["", "**None of the three candidates satisfied the clean-performance constraint.** "
                  "I applied the prespecified fallback: highest clean Recall@1, then highest mean corrupted Recall@1, "
                  "then smaller λ. This selection must not be reported as satisfying the clean-performance constraint."]
    lines += ["", "## Data, compute budget and scope", "",
              "- I reused 4,000 training places and 34,448 usable images. Each run used 3 epochs and 1,500 steps, "
              "with 8 places × 4 views per batch. The final seeds were 190223, 190224 and 190225; "
              "the base model, initialization, optimizer, sampling and additional augmentation matched the B control.",
              "- The three λ candidates used 4,500 steps. I reused the selected first seed and trained the other two final seeds "
              "for 3,000 steps in total; the full λ=0 check added 1,500 steps. This totals 9,000 new optimization steps. "
              "Teacher forward passes and tuning add compute beyond training a single control model.",
              "- SPEDTEST uses the same 607 clean gallery images, 607 query images and fixed corruptions. "
              "Stage 2 SPED results were already known, but I did not use Stage 3 SPED scores to select λ.",
              "- The GSV development places are held out from this fine-tuning run; they are not guaranteed to be absent from official pretraining.",
              "- My completed project covers Stages 1–3: reproduction and evaluation, augmentation controls, "
              "and the combined approach with ablation comparisons. External MSLS street-scene evaluation, confidence calibration, "
              "error-risk estimation and robot deployment are outside the completed scope.",
              "", "## Using the exported student", "",
              "I exported `outputs/c2c_v1/deployment/student.ckpt`. Inference requires no teacher: first encode the reference gallery "
              "with this student, then compare student descriptors of the query images against that gallery. "
              "I fixed the export seed at 190223 in advance, rather than selecting the best seed using SPED scores.", "",
              "Independent audit: `outputs/c2c_v1/audit.json` (`passed`).",
              "Training and selection records: `outputs/c2c_v1/final_runs.json`, `selection.json`, "
              "and `checks/lambda_zero_equivalence.json`.", "",
              "I implemented paired relatively clear/corrupted inputs, a frozen-teacher global-feature constraint, "
              "development-set selection, three-seed comparisons and student export. "
              "The MixVPR architecture, official weights and feature-distillation concept come from existing work; "
              "my contribution is their combined implementation and controlled evaluation for place recognition under corruption. "
              "I report C−A as the combined effect and C−B as the incremental effect of distillation, including decreases. "
              "See `SOURCES.md` for code and method attribution.", ""]
    output = Path(output)
    output.write_text("\n".join(lines), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=PROJECT / "stage03_feature_distillation/outputs/c2c_v1")
    parser.add_argument("--stage2-summary", type=Path,
                        default=PROJECT / "stage02_augmentation_baseline/outputs/controlled_v1/comparison/comparison.json")
    parser.add_argument("--project-experience-date", default="September 2025",
                        help="Narrative project date only; never alters experiment or audit timestamps")
    parser.add_argument("--output", type=Path, default=STAGE / "RESULTS.md")
    args = parser.parse_args()
    print(build_note(args.run_root.resolve(), args.output.resolve(), args.stage2_summary.resolve(),
                     args.project_experience_date))


if __name__ == "__main__":
    main()
