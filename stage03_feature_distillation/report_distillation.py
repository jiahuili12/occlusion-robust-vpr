"""Audit and report the matched Stage 2 augmentation versus Stage 3 distillation runs."""
from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import html
import json
import math
from pathlib import Path

import numpy as np

ARMS = ("augmented_ft", "distilled_ft")
METRICS = ("R@1", "R@5", "R@10")
CONDITIONS = ("clean", "occlusion_10", "occlusion_30", "occlusion_50", "blur_1", "blur_2", "blur_3",
              "brightness_050", "brightness_075", "brightness_125")
OFFICIAL_SHA256 = "97528606773e9920e93ca4d211daeabf1c7312480f38b45379ee5551a1b4dd24"
DEV_DATASET = "GSV-Cities-continuation-dev-cross-date"


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def training_projection(config):
    """Exclude precisely the intended treatment and provenance differences."""
    exclude = {"seed", "run_kind", "code_sha256", "teacher", "distillation", "lambda_distill"}
    return {k: v for k, v in config.items() if k not in exclude}


def validate_selection(selection):
    if selection.get("selection_dataset") != DEV_DATASET or not selection.get("frozen_utc"):
        raise ValueError("Selection must be a frozen GSV continuation-dev cross-date decision")
    lam = selection.get("selected_lambda")
    if not isinstance(lam, (int, float)) or not math.isfinite(lam) or lam <= 0:
        raise ValueError("Selected lambda must be a finite positive value")
    candidates = selection.get("candidates", [])
    if len(candidates) != 3 or {c.get("lambda") for c in candidates} != {0.1, 0.5, 1.0}:
        raise ValueError("Expected the three prespecified full-budget lambda candidates")
    if lam not in {c["lambda"] for c in candidates}:
        raise ValueError("Selected lambda was not evaluated on the development split")


def collect_runs(paths, selection, selection_hash):
    validate_selection(selection)
    runs = []
    for path in map(Path, paths):
        metrics_path = path / "metrics.json" if path.is_dir() else path
        value = json.loads(metrics_path.read_text(encoding="utf-8"))
        value["metrics_path"] = str(metrics_path.resolve())
        value["metrics_sha256"] = sha256(metrics_path)
        runs.append(value)
    if len(runs) != 6:
        raise ValueError("Final comparison requires exactly three runs per arm")
    keys = ("dataset", "evaluation_manifest_sha256", "reference_count", "query_count", "protocol",
            "reference_image_sha256", "query_image_sha256", "conditions", "corruption_seed",
            "precision", "interpolation", "input_size", "torch", "torchvision")
    for key in keys:
        if any(run.get(key) != runs[0].get(key) for run in runs):
            raise ValueError(f"Runs differ in {key}; use the same fixed evaluation protocol")
    if runs[0].get("dataset") != "SPEDTEST" or runs[0].get("reference_count") != 607 or runs[0].get("query_count") != 607:
        raise ValueError("This report expects the full 607-reference/607-query SPEDTEST protocol")
    identities = [(run.get("name"), run.get("training_seed")) for run in runs]
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate arm/training-seed pair")
    grouped = {arm: [r for r in runs if r.get("name") == arm] for arm in ARMS}
    if any(len(grouped[arm]) != 3 for arm in ARMS):
        raise ValueError("Expected three augmented_ft and three distilled_ft runs")
    seed_sets = [{r["training_seed"] for r in grouped[arm]} for arm in ARMS]
    if seed_sets[0] != seed_sets[1] or None in seed_sets[0]:
        raise ValueError("Both arms require the same three distinct training seeds")
    projected = []
    teacher = None
    distillation = None
    # The adapter script differs; all common model/data/metric/corruption source bytes must match.
    sources = None
    for run in runs:
        if run.get("gallery_corrupted") is not False:
            raise ValueError("Expected a clean reference gallery")
        if set(run.get("recall_percent", {})) != set(CONDITIONS):
            raise ValueError("Expected clean plus the nine prespecified corruption conditions")
        config = run["training_config"]
        if config.get("seed") != run["training_seed"] or config.get("variant") != "extra":
            raise ValueError("Training seed or extra augmentation arm metadata differs")
        if config.get("initial_checkpoint_sha256") != OFFICIAL_SHA256:
            raise ValueError("Both student arms must use the same verified official initialization")
        if config.get("target_steps") != 1500 or config.get("epochs") != 3:
            raise ValueError("All final runs require the same fixed 1,500-step, three-epoch budget")
        projected.append(training_projection(config))
        common_sources = {k.replace("\\", "/"): v for k, v in run.get("source_sha256", {}).items()
                          if Path(k).name not in ("evaluate_robustness.py", "evaluate_sped.py")}
        if not common_sources:
            raise ValueError("Missing evaluation source provenance")
        if sources is None:
            sources = common_sources
        elif sources != common_sources:
            raise ValueError("Model, data, metric or corruption source code differs")
        if run["name"] == "distilled_ft":
            if config.get("run_kind") != "controlled_distillation":
                raise ValueError("Distilled runs must be full controlled distillation runs")
            if config.get("lambda_distill") != selection["selected_lambda"]:
                raise ValueError("Distillation lambda differs from the frozen development selection")
            if run.get("selection_sha256") != selection_hash:
                raise ValueError("Distillation runs do not reference this exact frozen selection")
            if not config.get("teacher") or not config.get("distillation"):
                raise ValueError("Missing frozen teacher or distillation loss provenance")
            if (config["teacher"].get("checkpoint_sha256") != OFFICIAL_SHA256 or
                    config["teacher"].get("frozen") is not True):
                raise ValueError("Teacher must remain frozen at the verified official checkpoint")
            if config["distillation"].get("weight") != selection["selected_lambda"]:
                raise ValueError("Distillation loss weight differs from the selected lambda")
            if teacher is None:
                teacher, distillation = config["teacher"], config["distillation"]
            elif teacher != config["teacher"] or distillation != config["distillation"]:
                raise ValueError("Teacher or distillation settings differ across training seeds")
        elif config.get("run_kind") != "controlled_fine_tuning":
            raise ValueError("Baseline must be the completed Stage 2 extra-augmentation arm")
        # Recompute derived metrics instead of trusting precomputed drops or macro means.
        for condition in CONDITIONS:
            vals = run["recall_percent"][condition]
            if set(vals) != set(METRICS) or any(not isinstance(vals[m], (int, float)) or
                                               not math.isfinite(vals[m]) or not 0 <= vals[m] <= 100 for m in METRICS):
                raise ValueError("Invalid Recall values")
            if not vals["R@1"] <= vals["R@5"] <= vals["R@10"]:
                raise ValueError("Recall must be monotonic in retrieval depth")
        run["drop_from_clean_pp"] = {c: {m: run["recall_percent"]["clean"][m] - run["recall_percent"][c][m]
                                             for m in METRICS} for c in CONDITIONS}
        run["macro_corrupted_recall_percent"] = {m: float(np.mean([run["recall_percent"][c][m]
                                                                  for c in CONDITIONS if c != "clean"])) for m in METRICS}
    if any(p != projected[0] for p in projected):
        raise ValueError("Training configurations differ beyond distillation treatment, seed, and implementation provenance")
    return runs


def aggregate(values):
    arr = np.asarray(values, dtype=float)
    return {"mean": float(arr.mean()), "sample_std": float(arr.std(ddof=1))}


def summarise(runs, selection):
    by_arm = {a: sorted((r for r in runs if r["name"] == a), key=lambda r: r["training_seed"]) for a in ARMS}
    arms = {}
    for name, members in by_arm.items():
        conditions = {}
        for condition in CONDITIONS:
            conditions[condition] = {}
            for metric in METRICS:
                values = aggregate([r["recall_percent"][condition][metric] for r in members])
                drops = aggregate([r["drop_from_clean_pp"][condition][metric] for r in members])
                conditions[condition][metric] = {"mean_percent": values["mean"], "sample_std_pp": values["sample_std"],
                    "mean_drop_from_clean_pp": drops["mean"], "drop_sample_std_pp": drops["sample_std"]}
        macro = {}
        for metric in METRICS:
            values = aggregate([r["macro_corrupted_recall_percent"][metric] for r in members])
            macro[metric] = {"mean_percent": values["mean"], "sample_std_pp": values["sample_std"]}
        arms[name] = {"run_count": len(members), "training_seeds": [r["training_seed"] for r in members],
                      "conditions": conditions, "macro_corrupted_recall_percent": macro}
    paired = []
    for base, student in zip(by_arm[ARMS[0]], by_arm[ARMS[1]]):
        paired.append({"seed": base["training_seed"], "differences_pp": {
            c: {m: student["recall_percent"][c][m] - base["recall_percent"][c][m] for m in METRICS} for c in CONDITIONS},
            "macro_corrupted_difference_pp": {m: student["macro_corrupted_recall_percent"][m] -
                                                base["macro_corrupted_recall_percent"][m] for m in METRICS},
            "drop_reduction_pp": {c: {m: base["drop_from_clean_pp"][c][m] -
                                       student["drop_from_clean_pp"][c][m] for m in METRICS} for c in CONDITIONS}})
    differences = {c: {m: aggregate([r["differences_pp"][c][m] for r in paired]) for m in METRICS} for c in CONDITIONS}
    macro_delta = {m: aggregate([r["macro_corrupted_difference_pp"][m] for r in paired]) for m in METRICS}
    return {"dataset": runs[0]["dataset"], "arms": arms,
            "comparisons": {"distilled_minus_augmented_pp": differences,
                            "macro_corrupted_difference_pp": macro_delta,
                            "paired_training_seed_differences": paired},
            "selection": selection,
            "compute_budget": {"optimizer_steps_per_final_run": 1500, "epochs_per_final_run": 3,
                               "final_seeds_per_arm": 3, "lambda_candidates": [0.1, 0.5, 1.0],
                               "tuning_steps_per_candidate": 1500, "tuning_total_steps": 4500,
                               "selected_candidate_reused_as_first_final_seed": True,
                               "additional_steps_for_other_two_final_distillation_seeds": 3000,
                               "distillation_unique_training_steps_excluding_control_audit": 7500,
                               "lambda_zero_control_audit_steps": 1500,
                               "note": "Matched optimizer budgets do not imply matched compute: teacher inference adds cost; lambda tuning is additional."},
            "evaluation_manifest_sha256": runs[0]["evaluation_manifest_sha256"],
            "source_metrics": [{"path": r["metrics_path"], "sha256": r["metrics_sha256"]} for r in runs],
            "notes": ["Mean/sample SD across three matched training seeds; not a confidence interval or significance test.",
                      "Macro Recall averages only the nine fixed synthetic corruption conditions, excluding clean.",
                      "Positive distilled-minus-augmented differences indicate improvement; positive clean-minus-corrupted values indicate degradation.",
                      "Teacher sees the base RandAugment view without additional targeted corruptions; this view is not completely clean.",
                      "SPEDTEST was excluded from lambda selection, but its Stage 2 results had already been observed.",
                      "GSV development places are held out from this continued training, not necessarily from official pretraining.",
                      "These retrieval results do not demonstrate guaranteed recognition, uncertainty calibration, or real robot deployment."]}


def plot_results(summary, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
    x = np.arange(len(CONDITIONS))
    for idx, arm in enumerate(ARMS):
        values = summary["arms"][arm]["conditions"]
        positions = x + (idx - .5) * .36
        color = ["#d97706", "#047857"][idx]
        axes[0].bar(positions, [values[c]["R@1"]["mean_percent"] for c in CONDITIONS], width=.36, color=color,
                    yerr=[values[c]["R@1"]["sample_std_pp"] for c in CONDITIONS], capsize=3,
                    label=["Stage 2: extra augmentation", "Stage 3: feature distillation"][idx])
        axes[1].bar(positions, [values[c]["R@1"]["mean_drop_from_clean_pp"] for c in CONDITIONS], width=.36, color=color,
                    yerr=[values[c]["R@1"]["drop_sample_std_pp"] for c in CONDITIONS], capsize=3)
    axes[0].set(ylim=(0, 100), ylabel="Recall@1 (%)", title=f"SPEDTEST | selected lambda = {summary['selection']['selected_lambda']:g} | 3 matched seeds")
    axes[0].legend(loc="lower left")
    axes[1].set_ylabel("Clean minus corrupted R@1 (pp)")
    axes[1].set_xticks(x, CONDITIONS, rotation=28, ha="right")
    axes[1].axhline(0, color="#334155", linewidth=.8)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.2)
    fig.savefig(output / "distillation_comparison.png", dpi=180)
    fig.savefig(output / "distillation_comparison.svg")
    plt.close(fig)
    return output / "distillation_comparison.png"


def build_report(runs, selection, selection_path, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarise(runs, selection)
    summary["selection_path"] = str(Path(selection_path).resolve())
    summary["selection_sha256"] = sha256(selection_path)
    (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = []
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "condition", "training_runs", "R@1_percent", "R@5_percent", "R@10_percent", "R@1_sample_std_pp", "clean_minus_condition_R@1_pp"])
        for arm in ARMS:
            for condition, values in summary["arms"][arm]["conditions"].items():
                vals = [values[m]["mean_percent"] for m in METRICS]
                std, drop = values["R@1"]["sample_std_pp"], values["R@1"]["mean_drop_from_clean_pp"]
                writer.writerow([arm, condition, 3, *vals, std, drop])
                cells = [arm, condition, *[f"{v:.2f}" for v in vals], f"{std:.2f}", f"{drop:+.2f}"]
                rows.append("<tr>" + "".join(f"<td>{html.escape(c)}</td>" for c in cells) + "</tr>")
    with (output / "paired_seed_differences.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["seed", "condition", "R@1_difference_pp", "R@5_difference_pp", "R@10_difference_pp", "R@1_drop_reduction_pp"])
        for pair in summary["comparisons"]["paired_training_seed_differences"]:
            for condition in CONDITIONS:
                writer.writerow([pair["seed"], condition, *[pair["differences_pp"][condition][m] for m in METRICS], pair["drop_reduction_pp"][condition]["R@1"]])
    chart = plot_results(summary, output)
    image = '<img alt="Recall and degradation comparison" src="data:image/png;base64,' + base64.b64encode(chart.read_bytes()).decode() + '">'
    deltas = []
    for condition, metrics in summary["comparisons"]["distilled_minus_augmented_pp"].items():
        deltas.append("<tr><td>" + html.escape(condition) + "</td>" + "".join(
            f"<td>{metrics[m]['mean']:+.2f} ± {metrics[m]['sample_std']:.2f}</td>" for m in METRICS) + "</tr>")
    macro = summary["comparisons"]["macro_corrupted_difference_pp"]["R@1"]
    note = " ".join(summary["notes"])
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Stage 03 feature distillation</title>
<style>body{{font:15px system-ui;color:#172033;max-width:1280px;margin:32px auto;padding:0 20px;background:#f6f8fc}}h1{{font-size:30px}}table{{border-collapse:collapse;width:100%;background:white;margin:18px 0}}td,th{{padding:9px;border:1px solid #dde3ed;text-align:right}}td:first-child,td:nth-child(2),th:first-child{{text-align:left}}th{{background:#e9eef6}}img{{max-width:100%;background:white}}.note{{background:#e8effa;padding:18px;border-radius:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:18px}}</style>
<h1>Stage 03 · Clean-to-corrupted feature distillation</h1>
<p>SPEDTEST · 607 clean reference images · 607 queries per condition · FP32 · exact squared-L2 search</p>
<p>Selected lambda: <strong>{selection['selected_lambda']:g}</strong>. The selection was fixed using cross-date GSV development retrieval before these Stage 3 SPED evaluations.</p>
<p class="note">{html.escape(note)}</p>
<p>Each final run used 1,500 optimizer steps. Three lambda trials used 4,500 steps; the selected first-seed trial was reused, followed by two other seeds (3,000 steps). A separate lambda-zero equivalence audit used 1,500 steps. Teacher inference adds compute.</p>
<p>Nine-condition macro Recall@1 change: <strong>{macro['mean']:+.2f} ± {macro['sample_std']:.2f} pp</strong> (paired training-seed mean ± sample SD).</p>
{image}<h2>Recall and degradation</h2><table><tr><th>Arm</th><th>Condition</th><th>R@1 %</th><th>R@5 %</th><th>R@10 %</th><th>R@1 SD pp</th><th>Clean loss pp</th></tr>{''.join(rows)}</table>
<h2>Distillation minus extra augmentation</h2><p>Paired differences, mean ± sample SD in percentage points. Negative differences are retained.</p>
<table><tr><th>Condition</th><th>R@1</th><th>R@5</th><th>R@10</th></tr>{''.join(deltas)}</table>
<h2>Protocol and selection provenance</h2><pre>{html.escape(json.dumps(summary, indent=2))}</pre></html>'''
    (output / "report.html").write_text(document, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    runs = collect_runs(args.runs, selection, sha256(args.selection))
    build_report(runs, selection, args.selection, args.output)
    print(f"Report: {args.output / 'report.html'}")


if __name__ == "__main__":
    main()
