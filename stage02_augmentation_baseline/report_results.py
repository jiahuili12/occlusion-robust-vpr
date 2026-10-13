"""Compare completed robustness runs without mixing protocols or hiding clean losses."""
from __future__ import annotations

import argparse
import base64
import csv
import html
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def collect_runs(paths):
    runs = []
    for path in map(Path, paths):
        metrics_path = path / "metrics.json" if path.is_dir() else path
        value = json.loads(metrics_path.read_text(encoding="utf-8"))
        value["metrics_path"] = str(metrics_path.resolve())
        runs.append(value)
    if not runs:
        raise ValueError("No completed runs")
    # Different image bytes, ground truth, mask placement or preprocessing are not a fair arm comparison.
    for key in ("dataset", "evaluation_manifest_sha256", "precision", "interpolation", "input_size", "torch", "torchvision"):
        if any(run[key] != runs[0][key] for run in runs):
            raise ValueError(f"Runs differ in {key}; evaluate all arms using the same fixed protocol")
    for run in runs:
        if run.get("gallery_corrupted") is not False:
            raise ValueError("Expected a clean reference gallery")
        if set(run["recall_percent"]) != set(runs[0]["recall_percent"]):
            raise ValueError("Condition mismatch")
    identities = [(run["name"], run.get("training_seed")) for run in runs]
    if len(identities) != len(set(identities)):
        raise ValueError("Duplicate arm/training-seed pair: do not count a repeated evaluation as another training run")
    trained = [run for run in runs if run["name"] != "official"]
    if trained:
        # Only the augmentation arm and random seed may differ in matched training.
        configs = [{key: value for key, value in run["training_config"].items() if key not in ("variant", "seed")}
                   for run in trained]
        if any(config != configs[0] for config in configs):
            raise ValueError("Fine-tuning runs differ beyond augmentation variant and random seed")
    original_seeds = {run["training_seed"] for run in runs if run["name"] == "original_ft"}
    extra_seeds = {run["training_seed"] for run in runs if run["name"] == "augmented_ft"}
    if original_seeds and extra_seeds and original_seeds != extra_seeds:
        raise ValueError("The two fine-tuning arms must contain the same training seeds")
    return runs


def summarise(runs):
    grouped = defaultdict(list)
    for run in runs:
        grouped[run["name"]].append(run)
    summary = {}
    for name, members in grouped.items():
        conditions = {}
        for condition in members[0]["recall_percent"]:
            conditions[condition] = {}
            for metric in ("R@1", "R@5", "R@10"):
                vals = np.array([run["recall_percent"][condition][metric] for run in members], dtype=float)
                drops = np.array([run["drop_from_clean_pp"][condition][metric] for run in members], dtype=float)
                conditions[condition][metric] = {
                    "mean_percent": float(vals.mean()),
                    "sample_std_pp": float(vals.std(ddof=1)) if len(vals) > 1 else None,
                    "mean_drop_from_clean_pp": float(drops.mean()),
                }
        summary[name] = {"run_count": len(members), "training_seeds": [r.get("training_seed") for r in members],
                         "conditions": conditions}
    comparisons = {}
    for target, reference in (("original_ft", "official"), ("augmented_ft", "official"),
                              ("augmented_ft", "original_ft")):
        if target not in summary or reference not in summary:
            continue
        key = f"{target}_minus_{reference}_pp"
        comparison = {condition: {metric: summary[target]["conditions"][condition][metric]["mean_percent"] -
                                  summary[reference]["conditions"][condition][metric]["mean_percent"]
                                  for metric in ("R@1", "R@5", "R@10")}
                      for condition in summary[target]["conditions"]}
        comparisons[key] = comparison
        if reference == "original_ft":
            by_seed = {run["training_seed"]: run for run in grouped[reference]}
            paired = []
            for run in grouped[target]:
                if run["training_seed"] in by_seed:
                    base = by_seed[run["training_seed"]]
                    paired.append({"seed": run["training_seed"], "differences_pp": {
                        condition: {metric: run["recall_percent"][condition][metric] - base["recall_percent"][condition][metric]
                                    for metric in ("R@1", "R@5", "R@10")}
                        for condition in run["recall_percent"]}})
            comparisons["paired_training_seed_differences"] = paired
    return {"arms": summary, "comparisons": comparisons}


def plot_results(summary, output):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return None
    arms = summary["arms"]
    names = sorted(arms, key=lambda name: {"official": 0, "original_ft": 1, "augmented_ft": 2}.get(name, 3))
    conditions = list(arms[names[0]]["conditions"])
    x = np.arange(len(conditions))
    width = 0.8 / len(names)
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True, constrained_layout=True)
    colors = ["#475569", "#2563eb", "#d97706", "#059669"]
    for i, name in enumerate(names):
        positions = x + (i - (len(names)-1)/2)*width
        recalls = [arms[name]["conditions"][condition]["R@1"]["mean_percent"] for condition in conditions]
        drops = [arms[name]["conditions"][condition]["R@1"]["mean_drop_from_clean_pp"] for condition in conditions]
        std = [arms[name]["conditions"][condition]["R@1"]["sample_std_pp"] or 0 for condition in conditions]
        label = f"{name} (n={arms[name]['run_count']})"
        axes[0].bar(positions, recalls, width, label=label, color=colors[i % len(colors)], yerr=std, capsize=2)
        axes[1].bar(positions, drops, width, color=colors[i % len(colors)])
    axes[0].set_ylabel("Recall@1 (%)")
    axes[0].set_ylim(0, 100)
    axes[0].legend(ncol=min(3, len(names)), loc="lower left")
    axes[0].set_title(f"{summary.get('dataset', 'Benchmark')}: fixed corruptions, clean reference gallery")
    axes[1].set_ylabel("Clean minus corrupted R@1 (pp)")
    axes[1].axhline(0, color="#334155", linewidth=0.8)
    axes[1].set_xticks(x, conditions, rotation=28, ha="right")
    for axis in axes:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.2)
    fig.savefig(output / "robustness_comparison.png", dpi=180)
    fig.savefig(output / "robustness_comparison.svg")
    plt.close(fig)
    return output / "robustness_comparison.png"


def build_report(runs, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summary = summarise(runs)
    summary.update(dataset=runs[0]["dataset"], evaluation_manifest_sha256=runs[0]["evaluation_manifest_sha256"],
                   source_metrics=[r["metrics_path"] for r in runs],
                   note="Percentage-point differences. Mean/std only aggregate independent supplied training seeds. "
                        "One seed provides no estimate of run-to-run variability; no significance claim is made.")
    (output / "comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    rows = []
    with (output / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(["arm", "condition", "training_runs", "R@1_percent", "R@5_percent", "R@10_percent",
                         "R@1_sample_std_pp", "clean_minus_condition_R@1_pp"])
        for name, arm in summary["arms"].items():
            for condition, metrics in arm["conditions"].items():
                values = [metrics[m]["mean_percent"] for m in ("R@1", "R@5", "R@10")]
                std = metrics["R@1"]["sample_std_pp"]
                drop = metrics["R@1"]["mean_drop_from_clean_pp"]
                writer.writerow([name, condition, arm["run_count"], *values, std, drop])
                cells = [html.escape(name), html.escape(condition), str(arm["run_count"]),
                         *(f"{value:.2f}" for value in values), "n/a" if std is None else f"{std:.2f}", f"{drop:+.2f}"]
                rows.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in cells) + "</tr>")
    chart = plot_results(summary, output)
    image = ""
    if chart:
        image = '<img alt="Recall and degradation plot" src="data:image/png;base64,' + base64.b64encode(chart.read_bytes()).decode() + '">'
    deltas = []
    for label, conditions in summary["comparisons"].items():
        if label == "paired_training_seed_differences":
            continue
        body = "".join(f"<tr><td>{html.escape(condition)}</td><td>{metrics['R@1']:+.2f}</td>"
                       f"<td>{metrics['R@5']:+.2f}</td><td>{metrics['R@10']:+.2f}</td></tr>"
                       for condition, metrics in conditions.items())
        deltas.append(f"<h3>{html.escape(label)}</h3><table><tr><th>Condition</th><th>R@1</th><th>R@5</th><th>R@10</th></tr>{body}</table>")
    note = ("A fair augmentation comparison is augmented_ft minus original_ft. The official checkpoint is an anchor: "
            "its difference also includes continued training. A positive clean-minus-corrupted value is a loss, "
            "while a positive arm-minus-baseline value is an improvement. Synthetic corruption results do not "
            "establish real robot performance, unseen-place recognition or calibrated uncertainty. "
            "Any macro average refers only to the nine fixed corrupted conditions, excluding clean.")
    document = f'''<!doctype html><html lang="en"><meta charset="utf-8"><title>Stage 02 robustness comparison</title>
<style>body{{font:15px system-ui;color:#172033;max-width:1280px;margin:32px auto;padding:0 20px;background:#f6f8fc}}h1{{font-size:30px}}table{{border-collapse:collapse;width:100%;background:white;margin:18px 0}}td,th{{padding:9px;border:1px solid #dde3ed;text-align:right}}td:first-child,td:nth-child(2),th:first-child{{text-align:left}}th{{background:#e9eef6}}img{{max-width:100%;background:white}}.note{{background:#e8effa;padding:18px;border-radius:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;background:white;padding:18px}}</style>
<h1>Stage 02 · Controlled MixVPR robustness comparison</h1>
<p>{html.escape(runs[0]['dataset'])} · {runs[0]['reference_count']} clean reference images · {runs[0]['query_count']} queries per condition · FP32 · exact squared-L2 search</p>
<p class="note">{html.escape(note)}</p><p>{html.escape(summary['note'])}</p>{image}
<h2>Recall and degradation</h2><table><tr><th>Arm</th><th>Condition</th><th>Runs</th><th>R@1 %</th><th>R@5 %</th><th>R@10 %</th><th>R@1 std pp</th><th>Clean loss pp</th></tr>{''.join(rows)}</table>
<h2>Between-arm differences (percentage points)</h2>{''.join(deltas)}
<h2>Reproducibility</h2><pre>{html.escape(json.dumps(summary, indent=2))}</pre></html>'''
    (output / "report.html").write_text(document, encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", nargs="+", type=Path, required=True, help="Run folders or metrics.json files")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build_report(collect_runs(args.runs), args.output)
    print(f"Report: {args.output / 'report.html'}")


if __name__ == "__main__":
    main()
