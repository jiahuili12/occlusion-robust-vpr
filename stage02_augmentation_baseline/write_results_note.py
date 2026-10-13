"""Write the human-readable results note only from a completed, audited experiment."""
from __future__ import annotations

import json
from pathlib import Path


def main():
    stage = Path(__file__).resolve().parent
    run = stage / "outputs" / "controlled_v1"
    read = lambda path: json.loads(path.read_text(encoding="utf-8-sig"))
    status = read(run / "experiment_status.json")
    audit = read(run / "audit.json")
    if status.get("stage") != "completed" or audit.get("status") != "passed":
        raise RuntimeError("A completed and independently audited experiment is required")
    summary = read(run / "comparison" / "comparison.json")
    names = ["official", "original_ft", "augmented_ft"]
    arms = summary["arms"]
    labels = {
        "clean": "Clean images", "occlusion_10": "Occlusion 10%", "occlusion_30": "Occlusion 30%",
        "occlusion_50": "Occlusion 50%", "blur_1": "Gaussian blur σ=1", "blur_2": "Gaussian blur σ=2",
        "blur_3": "Gaussian blur σ=3", "brightness_050": "Brightness ×0.5",
        "brightness_075": "Brightness ×0.75", "brightness_125": "Brightness ×1.25",
    }
    def stat(arm, condition, metric="R@1"):
        return arms[arm]["conditions"][condition][metric]
    def value(arm, condition):
        return stat(arm, condition)["mean_percent"]
    def fmt(arm, condition):
        data = stat(arm, condition)
        return (f"{data['mean_percent']:.2f}" if data["sample_std_pp"] is None else
                f"{data['mean_percent']:.2f} ± {data['sample_std_pp']:.2f}")
    delta = summary["comparisons"]["augmented_ft_minus_original_ft_pp"]
    table = ["| Query condition | Official fixed weights | Original-augmentation fine-tuning | Extra-augmentation fine-tuning | Extra-augmentation gain (pp) |",
             "|---|---:|---:|---:|---:|"]
    for condition, label in labels.items():
        table.append(f"| {label} | " + " | ".join(fmt(arm, condition) for arm in names)
                     + f" | {delta[condition]['R@1']:+.2f} |")
    drops = ["| Condition | Official drop | Original-augmentation drop | Extra-augmentation drop |",
             "|---|---:|---:|---:|"]
    for condition in ("occlusion_30", "occlusion_50", "blur_3", "brightness_050"):
        drops.append(f"| {labels[condition]} | " + " | ".join(
            f"{stat(arm, condition)['mean_drop_from_clean_pp']:.2f}" for arm in names) + " |")
    means = {arm: sum(value(arm, c) for c in labels if c != "clean") / 9 for arm in names}
    clean_delta = delta["clean"]["R@1"]
    gains = [labels[c] for c in labels if delta[c]["R@1"] > 1e-9]
    losses = [labels[c] for c in labels if delta[c]["R@1"] < -1e-9]
    note = f"""# Stage 02 measured results: conventional augmentation baseline

Project experience: September 2025; repository experiment verification: October 2026.

Verification run date: **2026-10-12**. I retained the official checkpoint as the starting point, fine-tuned with original and extra augmentation across three seeds each, and evaluated all seven models. **The complete comparison is finished.** My subsequent Stage 3 combined method is documented in the [final results](../stage03_feature_distillation/RESULTS.md). The metrics below retain this experiment's recorded results.

## Measured performance

I measured **Recall@1 (%)** on the complete SPEDTEST dataset: 607 clean reference images and 607 queries per condition. Both fine-tuned groups report the mean ± sample standard deviation across three training seeds. The official checkpoint was not retrained and has one fixed result.

{chr(10).join(table)}

I define the contribution of extra augmentation as extra-augmentation fine-tuning minus original-augmentation fine-tuning. **The gain is {delta['occlusion_50']['R@1']:.2f} percentage points under 50% occlusion and {delta['blur_3']['R@1']:.2f} under strong blur at σ=3; clean-image performance changes by {clean_delta:+.2f} percentage points.** These comparisons share initialization, data, training steps, base augmentation, and evaluation inputs.

Conditions with higher means than original-augmentation fine-tuning: {', '.join(gains) or 'none'}. Conditions with lower means: {', '.join(losses) or 'none'}. Individual seeds still vary. The three-seed standard deviations are not confidence intervals for general street-scene performance, and I do not claim statistical significance.

Mean Recall@1 across the nine synthetic corruptions is **{means['official']:.2f}%** for the official checkpoint, **{means['original_ft']:.2f}%** for original-augmentation fine-tuning, and **{means['augmented_ft']:.2f}%** for extra-augmentation fine-tuning. This average covers only these nine fixed stress tests, not all weather, viewpoints, or real occlusions.

## Drop caused by corruption

I report the drops below in **percentage points**, calculated as clean Recall minus corrupted Recall for the same model. Smaller values indicate less degradation in that condition.

{chr(10).join(drops)}

The gain from extra augmentation and the drop from clean-query performance measure different effects. Changes relative to the official checkpoint also include continued training and cannot be attributed entirely to extra augmentation.

## Data and training budget

- I downloaded the complete GSV-Cities ZIP: 23,419,022,875 bytes (approximately 23.4 GB). I extracted only the selected place subset, retaining all available views for each place.
- Training: 4,000 places and 34,448 available images. Development: 500 places and 4,306 images. Place IDs and image files do not overlap between the splits.
- Each fine-tuning group used three seeds: 190223, 190224, 190225. Each run used 3 epochs and 1,500 steps, with 8 places × 4 views per step. Each epoch sampled 16,000 images, rather than visiting all saved images.
- I used MixVPR ResNet50/4096D, MultiSimilarity loss/miner, and SGD with learning rate 0.0003. I froze stem/layer1/layer2 and their BatchNorm statistics, training layer3 and the aggregator. I used the fixed final checkpoint without selecting weights from SPEDTEST scores.
- Extra augmentation included random rectangular occlusion (5–30% area), Gaussian blur (σ=0.2–2.0), and brightness changes (×0.6–1.4), added to the original RandAugment. Probabilities and other settings are in the configuration.
- I completed **controlled fine-tuning on a fixed subset with small batches and equal training budgets**, retaining the original network and loss. This does not reproduce the paper's full 80-epoch GSV-Cities training.
- I used SPEDTEST only for fixed evaluation. The GSV development places may have appeared in official pretraining and are held out only from this fine-tuning. MSLS is outside this experiment's scope.

## Charts, per-query results, and verification

![Recall and corruption-related drops for the three groups](outputs/controlled_v1/comparison/robustness_comparison.png)

- [Complete offline HTML report](outputs/controlled_v1/comparison/report.html): Recall@1/5/10, group differences, and training seeds.
- [CSV results](outputs/controlled_v1/comparison/comparison.csv) / [complete JSON](outputs/controlled_v1/comparison/comparison.json).
- [Independent result audit](outputs/controlled_v1/audit.json): checks the 1,500-step records of six runs, independently recomputes 127,470 hit values from 42,490 prediction rows, and verifies all Recall values, means, standard deviations, and group differences.
- Local archive/subset cross-check: `data/gsv_subset/subset_full_archive_crosscheck.json`, available after local preparation. All 38,754 images passed ZIP member, CRC, size, and split-fingerprint checks.
- Model checkpoints and logs are in `outputs/controlled_v1/training/`; per-query top-ten predictions and perturbation records are in `outputs/controlled_v1/evaluations/`.

The experiment verification record reports 41 relevant research-code tests passed and 1 skipped because of Windows symbolic-link permissions. I also completed a real-image training smoke run, full training, and independent result recomputation. These checks belong to the recorded verification run.

## Rerunning and viewing the completed Stage 3

Run the following command from the project root to validate and reuse completed results. Use a separate output directory for changes to data or training budgets, preserving this baseline.

```powershell
& .\\.venv\\Scripts\\python.exe .\\stage02_augmentation_baseline\\run_experiment.py --evaluation-only
```

See [EXPERIMENT_GUIDE.md](EXPERIMENT_GUIDE.md) for entry points and file relationships. In Stage 3, I completed the frozen teacher, same-image paired inputs, development retrieval split, and distillation training. I selected λ only on the development set; see the [method transition](NEXT_STAGE_DISTILLATION.md).

Combining extra augmentation and feature distillation yielded **68.75%** Recall@1 under 50% rectangular occlusion on SPED, compared with **59.97%** for this stage's original-augmentation fine-tuning: **+8.79 percentage points**, calculated from unrounded means. Distillation added **1.65 percentage points** over extra augmentation alone. Relative to extra augmentation, clean-image and nine-corruption average performance changed by **−0.88** and **−0.38** percentage points, respectively. The full comparison is in the [Stage 3 results](../stage03_feature_distillation/RESULTS.md).

The project concludes with Stages 1–3; I am not proceeding to Stages 4/5. My completed work covers controlled fine-tuning on a 4,000-place subset and fixed SPED evaluation. It does not include full paper retraining, external MSLS validation, risk calibration, or physical navigation.
"""
    (stage / "RESULTS.md").write_text(note, encoding="utf-8")
    print(stage / "RESULTS.md")


if __name__ == "__main__":
    main()
