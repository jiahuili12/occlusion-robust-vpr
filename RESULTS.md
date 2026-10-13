# My Results: Occlusion-Robust Visual Place Recognition

Project experience: September 2025; repository experiment verification: October 2026. I use the experience date as an archival label, separately from the dates of the recorded experiments. The experiment artifacts in this report are dated 2026-10-12; the Stage 2 and Stage 3 audit timestamps are 2026-10-12T17:40:49.105249+00:00 and 2026-10-12T19:01:07.976162+00:00, respectively. I preserve the original timestamps in JSON records, logs, and model files, and do not backdate these verified measurements to the experience month.

## My Main Result

**I combined additional data augmentation with feature distillation, increasing Recall@1 under 50% synthetic occlusion on SPEDTEST from 59.97% for the original-recipe control A to 68.75% for C, an improvement of +8.79 percentage points.**

I reproduced the baseline and conducted augmentation and clean-to-corrupted feature-distillation experiments using the [original authors' MixVPR model and pretrained weights](https://github.com/amaralibey/MixVPR). I credit the MixVPR architecture and original weights to their authors; my contribution focuses on combining robustness-training methods, controlled comparisons, and result analysis.

I compare A=original_ft (continued training with the original recipe), B=augmented_ft (additional corruption augmentation), and C=distilled_ft (augmentation combined with feature distillation), using matched optimizer-step budgets. A is a continued-training control, distinct from the unmodified official checkpoint. Each arm aggregates 3 matched training seeds; mean ± sample standard deviation describes training variability, not a confidence interval. The nine-corruption macro average excludes clean queries; pp denotes percentage points.

## My Complete A/B/C Comparison

| Condition | A R@1 (%) | B R@1 (%) | C R@1 (%) | C−A (pp) | C−B (pp) |
| --- | --- | --- | --- | --- | --- |
| Clean | 84.84 ± 0.29 | 85.12 ± 0.10 | 84.24 ± 0.10 | -0.60 | -0.88 |
| Occlusion 10% | 83.31 ± 0.19 | 83.36 ± 0.33 | 82.37 ± 0.16 | -0.93 | -0.99 |
| Occlusion 30% | 77.27 ± 0.16 | 79.13 ± 0.19 | 78.09 ± 0.33 | +0.82 | -1.04 |
| Occlusion 50% | 59.97 ± 1.03 | 67.11 ± 0.53 | 68.75 ± 0.25 | +8.79 | +1.65 |
| Blur 1 | 81.77 ± 0.19 | 83.20 ± 0.33 | 81.82 ± 0.34 | +0.05 | -1.37 |
| Blur 2 | 69.96 ± 0.25 | 73.64 ± 0.00 | 73.70 ± 0.19 | +3.73 | +0.05 |
| Blur 3 | 50.41 ± 0.29 | 59.58 ± 0.38 | 61.72 ± 0.34 | +11.31 | +2.14 |
| Brightness 0.50 | 84.18 ± 0.16 | 85.01 ± 0.16 | 83.20 ± 0.16 | -0.99 | -1.81 |
| Brightness 0.75 | 84.68 ± 0.16 | 84.73 ± 0.25 | 83.96 ± 0.41 | -0.71 | -0.77 |
| Brightness 1.25 | 84.29 ± 0.25 | 84.73 ± 0.10 | 83.47 ± 0.41 | -0.82 | -1.26 |
| Nine-corruption macro | 75.09 | 77.83 | 77.45 | +2.36 | -0.38 |

I use C−B to isolate the incremental effect of distillation beyond the augmentation baseline: +1.65 pp under 50% occlusion and +2.14 pp under severe blur (blur_3), compared with -0.88 pp on clean queries and -0.38 ± 0.17 pp for the macro average over nine fixed corruptions. The clean-query change for C relative to A is -0.60 pp. I retain all conditions showing regressions and limit my improvement claim to the conditions supported by these results.

## My Evaluation Scope and Verification Evidence

I evaluated all ten conditions on SPEDTEST using 607 clean reference images and 607 query images per condition, with a shared fixed corruption manifest. These image-retrieval experiments do not establish real-robot navigation, probability calibration, or universal robustness. My completed project scope ends at Stage 3.

I selected the distillation weight λ=1 on a separate GSV cross-date development retrieval set and froze the selection at `2026-10-12T18:48:55.282673+00:00`, before the final Stage 3 SPED evaluations. I had already observed Stage 2 SPED results. Development places were excluded from this continued training, but were not necessarily excluded from official pretraining. The teacher input retains the base RandAugment transformation, so the teacher view in clean-to-corrupted distillation is not entirely uncorrupted.

I checked the passed Stage 2 and Stage 3 audits, their shared `evaluation_manifest_sha256`, and the hash and freeze time of the Stage 3 selection file. The audits verify stored retrieval results against ground truth; they do not rerun network inference.

- Shared evaluation-manifest SHA-256: `06d0785c5252fd56dfeeab5252f00492ba02a97194af25f9f6aa1cdde8baad67`.
- [Stage 2 comparison JSON](stage02_augmentation_baseline/outputs/controlled_v1/comparison/comparison.json); [Stage 2 audit](stage02_augmentation_baseline/outputs/controlled_v1/audit.json).
- [Stage 3 comparison JSON](stage03_feature_distillation/outputs/c2c_v1/comparison/comparison.json); [locked selection](stage03_feature_distillation/outputs/c2c_v1/selection.json); [Stage 3 audit](stage03_feature_distillation/outputs/c2c_v1/audit.json).
- My [Stage 3 visual report](stage03_feature_distillation/outputs/c2c_v1/comparison/report.html) retains the complete C−B comparison, images, and raw provenance JSON.

I regenerate this summary from the artifacts above with `refresh_documentation.py`. The script updates documentation only; it does not train models, run evaluations, or modify experiment artifacts.
