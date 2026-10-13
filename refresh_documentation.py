"""Refresh presentation-only documentation from audited Stage 2/3 artifacts.

This script never trains, evaluates, or changes metrics, checkpoints, or logs.
Use --output-root to preview RESULTS.md and the four HTML reports elsewhere.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import html
import json
import math
from pathlib import Path, PureWindowsPath
import re
import sys


S2 = Path("stage02_augmentation_baseline/outputs/controlled_v1")
S3 = Path("stage03_feature_distillation/outputs/c2c_v1")
REPORTS = (
    Path("stage01_mixvpr_reproduction/outputs/sped_bilinear/report.html"),
    Path("stage01_mixvpr_reproduction/outputs/sped_bicubic/report.html"),
    S2 / "comparison/report.html",
    S3 / "comparison/report.html",
)
BEGIN = "<!-- BEGIN AUTHOR DOCUMENTATION SUMMARY -->"
END = "<!-- END AUTHOR DOCUMENTATION SUMMARY -->"
CONDITIONS = (
    "clean", "occlusion_10", "occlusion_30", "occlusion_50", "blur_1",
    "blur_2", "blur_3", "brightness_050", "brightness_075", "brightness_125",
)
LABELS = {
    "clean": "Clean", "occlusion_10": "Occlusion 10%",
    "occlusion_30": "Occlusion 30%", "occlusion_50": "Occlusion 50%",
    "blur_1": "Blur 1", "blur_2": "Blur 2", "blur_3": "Blur 3",
    "brightness_050": "Brightness 0.50", "brightness_075": "Brightness 0.75",
    "brightness_125": "Brightness 1.25",
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_text(path: Path) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"Required artifact is missing: {path}")
    # Preserve original newlines in raw HTML tables and provenance records.
    return path.read_bytes().decode("utf-8-sig")


def read_json(path: Path) -> dict:
    return json.loads(read_text(path))


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def artifact_path(root: Path, recorded: str) -> Path:
    """Resolve recorded Windows paths within this copy of the project."""
    parts = PureWindowsPath(recorded).parts
    for i, part in enumerate(parts):
        if part.startswith("stage0"):
            result = (root / Path(*parts[i:])).resolve()
            require(result.is_relative_to(root), f"Artifact escapes project: {recorded}")
            return result
    raise ValueError(f"Unrecognised project artifact path: {recorded}")


def load_context(root: Path) -> dict:
    s2_path, s3_path = root / S2 / "comparison/comparison.json", root / S3 / "comparison/comparison.json"
    s2, s3 = read_json(s2_path), read_json(s3_path)
    a2, a3 = read_json(root / S2 / "audit.json"), read_json(root / S3 / "audit.json")
    selection_path = root / S3 / "selection.json"
    selection = read_json(selection_path)
    for stage, audit in (("Stage 2", a2), ("Stage 3", a3)):
        require(audit.get("status") == "passed", f"{stage} audit must have status=passed")
    require(a2.get("comparison_sha256") == sha256(s2_path), "Stage 2 comparison changed since its passed audit")
    manifest = s2.get("evaluation_manifest_sha256")
    require(bool(manifest) and manifest == s3.get("evaluation_manifest_sha256") == a2.get("protocol_sha256"),
            "Stage 2/3 evaluation_manifest_sha256 must match")
    require(s2.get("dataset") == s3.get("dataset") == "SPEDTEST", "Expected matching SPEDTEST comparisons")
    selection_hash = sha256(selection_path)
    require(s3.get("selection_sha256") == selection_hash and s3.get("selection") == selection,
            "Stage 3 locked selection does not match comparison provenance")
    require(selection.get("constraint_satisfied") is True, "Selected model did not satisfy the recorded development constraint")
    require(a3.get("selection_precedes_all_stage3_sped_evaluations") is True,
            "Stage 3 audit has not confirmed selection was frozen before evaluation")
    require(a3.get("comparison_mean_sd_paired_differences_recomputed") is True,
            "Stage 3 audit has not confirmed comparison recomputation")
    require(a3.get("selection_recomputed", {}).get("lambda") == selection["selected_lambda"],
            "Stage 3 audit and locked selection disagree")
    frozen = datetime.fromisoformat(selection["frozen_utc"])
    require(frozen.tzinfo is not None, "Locked selection timestamp must include a timezone")
    audited_metrics = {artifact_path(root, e["folder"]) / "metrics.json": e["metrics_sha256"]
                       for e in a3["final_evaluations"]}
    source_records = s2["source_metrics"] + s3["source_metrics"]
    sources = sorted({entry["path"] if isinstance(entry, dict) else entry for entry in source_records})
    for entry in source_records:
        if isinstance(entry, dict):
            require(sha256(artifact_path(root, entry["path"])) == entry["sha256"],
                    f"Source metric hash differs: {entry['path']}")
    dates, counts = set(), set()
    for source in sources:
        path = artifact_path(root, source)
        metrics = read_json(path)
        require(metrics.get("evaluation_manifest_sha256") == manifest, f"Evaluation manifest differs: {path}")
        created = datetime.fromisoformat(metrics["created_utc"])
        dates.add(created.date().isoformat())
        counts.add((metrics["reference_count"], metrics["query_count"]))
        if path in audited_metrics:
            require(sha256(path) == audited_metrics[path], f"Metrics changed since Stage 3 audit: {path}")
        if metrics.get("name") == "distilled_ft":
            require(path in audited_metrics, f"Distilled evaluation is absent from passed audit: {path}")
            require(metrics.get("selection_sha256") == selection_hash and created > frozen,
                    f"Evaluation does not respect Stage 3 selection lock: {path}")
    require(len(counts) == 1, "Evaluation reference/query counts differ")
    arms = {"A": s2["arms"]["original_ft"], "B": s2["arms"]["augmented_ft"], "C": s3["arms"]["distilled_ft"]}
    require(arms["B"]["training_seeds"] == s3["arms"]["augmented_ft"]["training_seeds"], "Stage 2/3 B seeds differ")
    for letter, arm in arms.items():
        require(set(arm["conditions"]) == set(CONDITIONS), f"Arm {letter} must have all ten conditions")
        require(arm["training_seeds"] == arms["A"]["training_seeds"], "A/B/C training seeds must match")
        require(arm["run_count"] == len(arm["training_seeds"]), f"Arm {letter} run count and seeds differ")
        for condition in CONDITIONS:
            for metric in ("R@1", "R@5", "R@10"):
                value = arm["conditions"][condition][metric]["mean_percent"]
                require(math.isfinite(value) and 0 <= value <= 100, "Invalid recall value")
                if letter == "B":
                    other = s3["arms"]["augmented_ft"]["conditions"][condition][metric]["mean_percent"]
                    require(math.isclose(value, other, abs_tol=1e-9), "Stage 2/3 B means differ")
                if letter == "C":
                    baseline = arms["B"]["conditions"][condition][metric]["mean_percent"]
                    delta = s3["comparisons"]["distilled_minus_augmented_pp"][condition][metric]["mean"]
                    require(math.isclose(value - baseline, delta, abs_tol=1e-9), "Stage 3 C-B delta differs")
    reference_count, query_count = counts.pop()
    return dict(s2=s2, s3=s3, a2=a2, a3=a3, arms=arms, selection=selection,
                manifest=manifest, dates=sorted(dates), reference_count=reference_count, query_count=query_count)


def value(ctx: dict, arm: str, condition: str) -> float:
    return ctx["arms"][arm]["conditions"][condition]["R@1"]["mean_percent"]


def summary_rows(ctx: dict) -> list[list[str]]:
    rows = []
    for condition in CONDITIONS:
        means = [value(ctx, arm, condition) for arm in "ABC"]
        cells = []
        for arm, mean in zip("ABC", means):
            sd = ctx["arms"][arm]["conditions"][condition]["R@1"]["sample_std_pp"]
            cells.append(f"{mean:.2f} ± {sd:.2f}" if sd is not None else f"{mean:.2f}")
        rows.append([LABELS[condition], *cells, f"{means[2]-means[0]:+.2f}", f"{means[2]-means[1]:+.2f}"])
    means = [sum(value(ctx, a, c) for c in CONDITIONS if c != "clean") / (len(CONDITIONS) - 1) for a in "ABC"]
    rows.append(["Nine-corruption macro", *(f"{m:.2f}" for m in means), f"{means[2]-means[0]:+.2f}", f"{means[2]-means[1]:+.2f}"])
    return rows


HEADERS = ["Condition", "A R@1 (%)", "B R@1 (%)", "C R@1 (%)", "C−A (pp)", "C−B (pp)"]


def headline(ctx: dict) -> str:
    a, c = (value(ctx, arm, "occlusion_50") for arm in "AC")
    return (f"I combined additional data augmentation with feature distillation, increasing Recall@1 under "
            f"50% synthetic occlusion on SPEDTEST from {a:.2f}% for the original-recipe control A "
            f"to {c:.2f}% for C, an improvement of {c-a:+.2f} percentage points.")


def interpretation(ctx: dict) -> str:
    delta = ctx["s3"]["comparisons"]["distilled_minus_augmented_pp"]
    macro = ctx["s3"]["comparisons"]["macro_corrupted_difference_pp"]["R@1"]
    clean_ca = value(ctx, "C", "clean") - value(ctx, "A", "clean")
    return (f"I use C−B to isolate the incremental effect of distillation beyond the augmentation baseline: "
            f"{delta['occlusion_50']['R@1']['mean']:+.2f} pp under 50% occlusion and "
            f"{delta['blur_3']['R@1']['mean']:+.2f} pp under severe blur (blur_3), compared with "
            f"{delta['clean']['R@1']['mean']:+.2f} pp on clean queries and "
            f"{macro['mean']:+.2f} ± {macro['sample_std']:.2f} pp for the macro average over nine fixed corruptions. "
            f"The clean-query change for C relative to A is {clean_ca:+.2f} pp. "
            "I retain all conditions showing regressions and limit my improvement claim to the conditions supported by these results.")


def date_note(ctx: dict, experience: str) -> str:
    review_months = sorted({date[:7] for date in ctx["dates"]})
    months = ("January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December")
    review_label = ", ".join(f"{months[int(month[5:7])-1]} {month[:4]}" for month in review_months)
    return (f"Project experience: {experience}; repository experiment verification: {review_label}. "
            "I use the experience date as an archival label, separately from the dates of the recorded experiments. "
            f"The experiment artifacts in this report are dated {', '.join(ctx['dates'])}; "
            f"the Stage 2 and Stage 3 audit timestamps are {ctx['a2']['audited_utc']} and {ctx['a3']['audited_utc']}, respectively. "
            "I preserve the original timestamps in JSON records, logs, and model files, and do not backdate these verified measurements to the experience month.")


def definitions(ctx: dict) -> str:
    n = ctx["arms"]["A"]["run_count"]
    return ("I compare A=original_ft (continued training with the original recipe), "
            "B=augmented_ft (additional corruption augmentation), and "
            "C=distilled_ft (augmentation combined with feature distillation), using matched optimizer-step budgets. "
            "A is a continued-training control, distinct from the unmodified official checkpoint. "
            f"Each arm aggregates {n} matched training seeds; mean ± sample standard deviation describes training variability, not a confidence interval. "
            "The nine-corruption macro average excludes clean queries; pp denotes percentage points.")


def make_results(ctx: dict, experience: str) -> str:
    rows = summary_rows(ctx)
    table = "\n".join(["| " + " | ".join(HEADERS) + " |", "| " + " | ".join(["---"] * len(HEADERS)) + " |"] +
                      ["| " + " | ".join(row) + " |" for row in rows])
    return f"""# My Results: Occlusion-Robust Visual Place Recognition

{date_note(ctx, experience)}

## My Main Result

**{headline(ctx)}**

I reproduced the baseline and conducted augmentation and clean-to-corrupted feature-distillation experiments using the [original authors' MixVPR model and pretrained weights](https://github.com/amaralibey/MixVPR). I credit the MixVPR architecture and original weights to their authors; my contribution focuses on combining robustness-training methods, controlled comparisons, and result analysis.

{definitions(ctx)}

## My Complete A/B/C Comparison

{table}

{interpretation(ctx)}

## My Evaluation Scope and Verification Evidence

I evaluated all ten conditions on SPEDTEST using {ctx['reference_count']} clean reference images and {ctx['query_count']} query images per condition, with a shared fixed corruption manifest. These image-retrieval experiments do not establish real-robot navigation, probability calibration, or universal robustness. My completed project scope ends at Stage 3.

I selected the distillation weight λ={ctx['selection']['selected_lambda']:g} on a separate GSV cross-date development retrieval set and froze the selection at `{ctx['selection']['frozen_utc']}`, before the final Stage 3 SPED evaluations. I had already observed Stage 2 SPED results. Development places were excluded from this continued training, but were not necessarily excluded from official pretraining. The teacher input retains the base RandAugment transformation, so the teacher view in clean-to-corrupted distillation is not entirely uncorrupted.

I checked the passed Stage 2 and Stage 3 audits, their shared `evaluation_manifest_sha256`, and the hash and freeze time of the Stage 3 selection file. The audits verify stored retrieval results against ground truth; they do not rerun network inference.

- Shared evaluation-manifest SHA-256: `{ctx['manifest']}`.
- [Stage 2 comparison JSON]({(S2 / 'comparison/comparison.json').as_posix()}); [Stage 2 audit]({(S2 / 'audit.json').as_posix()}).
- [Stage 3 comparison JSON]({(S3 / 'comparison/comparison.json').as_posix()}); [locked selection]({(S3 / 'selection.json').as_posix()}); [Stage 3 audit]({(S3 / 'audit.json').as_posix()}).
- My [Stage 3 visual report]({(S3 / 'comparison/report.html').as_posix()}) retains the complete C−B comparison, images, and raw provenance JSON.

I regenerate this summary from the artifacts above with `refresh_documentation.py`. The script updates documentation only; it does not train models, run evaluations, or modify experiment artifacts.
"""


def strip_summary(text: str) -> str:
    return re.sub(re.escape(BEGIN) + r".*?" + re.escape(END) + r"\r?\n?", "", text, flags=re.S)


def protected_parts(text: str) -> dict[str, list[str]]:
    text = strip_summary(text)
    return {"images": re.findall(r"data:image[^\"'\s<>]+", text),
            "pre": re.findall(r"<pre\b[^>]*>.*?</pre>", text, flags=re.S | re.I),
            "tables": re.findall(r"<table\b[^>]*>.*?</table>", text, flags=re.S | re.I)}


def make_report(original: str, rel: Path, ctx: dict, experience: str) -> str:
    text = strip_summary(original)
    stage = 1 if rel.parts[0].startswith("stage01") else 2 if rel.parts[0].startswith("stage02") else 3
    titles = {1: "Stage 01 — My MixVPR Baseline Reproduction", 2: "Stage 02 — My Augmentation Comparison", 3: "Stage 03 — My Augmentation and Feature-Distillation Results"}
    title = titles[stage]
    text, count = re.subn(r"<title>.*?</title>", lambda _: f"<title>{title}</title>", text, count=1, flags=re.S)
    require(count == 1, f"Missing HTML title: {rel}")
    text, count = re.subn(r"<h1\b[^>]*>.*?</h1>", lambda _: f"<h1>{title}</h1>", text, count=1, flags=re.S)
    require(count == 1, f"Missing HTML h1: {rel}")
    # Only prose fragments are edited. Raw numeric tables, images and pre JSON remain byte-equivalent.
    chunks = re.split(r"(<(?:table|pre)\b[^>]*>.*?</(?:table|pre)>)", text, flags=re.S | re.I)
    for i in range(0, len(chunks), 2):
        part = chunks[i]
        part = part.replace("Official pretrained checkpoint, evaluated without fine-tuning.", "I evaluated the original authors' pretrained MixVPR checkpoint without fine-tuning.")
        part = part.replace("No artificial occlusion was added in this stage.", "I added no artificial occlusion in this stage.")
        part = part.replace("<p>Protocol: ", "<p>I used this protocol: ")
        part = part.replace("<p>Resize: ", "<p>I evaluated with resize interpolation: ")
        part = part.replace("A fair augmentation comparison is augmented_ft minus original_ft.", "I isolate the augmentation effect with augmented_ft minus original_ft.")
        part = part.replace("The official checkpoint is an anchor: its difference also includes continued training.", "I retain the original authors' official checkpoint as an anchor; comparison with it also includes continued training.")
        part = part.replace("<p>Percentage-point differences.", "<p>I report percentage-point differences.")
        part = part.replace("<p>Selected lambda: ", "<p>I selected lambda: ")
        part = part.replace("The selection was fixed using cross-date GSV development retrieval before these Stage 3 SPED evaluations.", "I fixed this selection using cross-date GSV development retrieval before these Stage 3 SPED evaluations.")
        part = part.replace("Mean/sample SD across three matched training seeds;", "I report mean/sample SD across three matched training seeds;")
        part = part.replace("<p>Each final run used ", "<p>I used the following budget for each final run: ")
        part = part.replace("<p>Nine-condition macro Recall@1 change: ", "<p>I measured this nine-condition macro Recall@1 change: ")
        part = part.replace("<p>Paired differences, mean", "<p>I report paired differences, mean")
        part = part.replace("Negative differences are retained.", "I retain negative differences.")
        chunks[i] = part
    text = "".join(chunks)
    paragraphs = [date_note(ctx, experience),
                  "I use the original MixVPR authors' architecture and public pretrained weights for reproduction and subsequent experiments. I credit the original MixVPR method to its authors and preserve this report's original images, numeric tables, and raw JSON records."]
    if stage == 1:
        paragraphs.append("I reproduce place-retrieval performance with the original weights and compare image-interpolation settings to establish a reference for subsequent controlled experiments.")
    elif stage == 2:
        paragraphs.append("I compare the original training recipe with additional corruption augmentation under matched training-step budgets and fixed evaluation conditions.")
    else:
        paragraphs.extend([headline(ctx), definitions(ctx)])
    section = BEGIN + '\n<section class="note" id="author-documentation-summary">\n'
    section += "\n".join(f"<p>{html.escape(p)}</p>" for p in paragraphs)
    section += '<p>Original method: <a href="https://github.com/amaralibey/MixVPR">MixVPR — original authors\' repository</a>.</p>'
    if stage == 3:
        section += "<h2>My Overall Results: A/B/C Recall@1 Across All Conditions</h2><table><tr>"
        section += "".join(f"<th>{html.escape(h)}</th>" for h in HEADERS) + "</tr>"
        section += "".join("<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in summary_rows(ctx))
        section += f"</table><p>{html.escape(interpretation(ctx))}</p><p>I retain the complete supporting C−B comparison and original experiment records below.</p>"
    section += "\n</section>\n" + END + "\n"
    text = re.sub(r"(</h1>)\r?\n?", lambda m: m.group(1) + "\n" + section, text, count=1)
    require(protected_parts(original) == protected_parts(text), f"Protected HTML content changed: {rel}")
    return text


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parent,
                        help="Read audited artifacts from this project (default: script directory)")
    parser.add_argument("--output-root", type=Path,
                        help="Write RESULTS.md and four HTML reports here (default: project root)")
    parser.add_argument("--experience-period", default="September 2025",
                        help="Experience label only; never changes actual experiment dates")
    args = parser.parse_args()
    root = args.project_root.resolve()
    output = args.output_root.resolve() if args.output_root else root
    try:
        ctx = load_context(root)
        pending = {Path("RESULTS.md"): make_results(ctx, args.experience_period)}
        for rel in REPORTS:
            pending[rel] = make_report(read_text(root / rel), rel, ctx, args.experience_period)
        # Finish validation and rendering before any presentation file is written.
        for rel, text in pending.items():
            destination = output / rel
            destination.parent.mkdir(parents=True, exist_ok=True)
            payload = text.encode("utf-8")
            if not destination.exists() or destination.read_bytes() != payload:
                destination.write_bytes(payload)
        print(f"Refreshed {len(pending)} presentation files in {output}")
        print(f"SPEDTEST occlusion_50 C-A: {value(ctx, 'C', 'occlusion_50') - value(ctx, 'A', 'occlusion_50'):+.2f} pp")
        return 0
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Documentation refresh failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
