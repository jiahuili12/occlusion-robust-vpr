# Stage 03 · My combined augmentation and feature-distillation approach

Project experience: September 2025; repository experiment verification: October 2026.

Recorded training and evaluation completion: `2026-10-12T19:00:41.505159+00:00`; independent artifact audit: `2026-10-12T19:01:07.976162+00:00`. The project-experience date is used in my CV narrative; the actual timestamps in the logs and artifacts are preserved.

**I implemented and evaluated a combination of additional augmentation and feature distillation (C) using the official MixVPR model. Under 50% synthetic occlusion on SPEDTEST, mean Recall@1 across three seeds changed from 59.97% with Stage 2 fine-tuning using the original augmentation (A) to 68.75% with C: a difference of +8.79 percentage points (pp).**

I use C−A as the primary comparison for the combined approach and retain the additional-augmentation baseline (B) to measure the incremental effect of distillation. Under 50% occlusion, C−B is +1.65 pp; I therefore do not attribute the entire C−A difference to distillation. Development-set selection chose λ=1. Relative to A, C changes mean Recall@1 across the nine corruptions by +2.36 pp and clean-image Recall@1 by -0.60 pp. Relative to B, its nine-corruption mean decreases by 0.38 pp, while its clean-image Recall@1 changes by -0.88 pp.

## My three comparison groups

| Group | Configuration | Role in the comparison |
|---|---|---|
| A | Stage 2 `original_ft`: fine-tuning with the original base RandAugment | Primary baseline for the combined approach |
| B | Stage 2 `augmented_ft`: fine-tuning with additional occlusion, blur and brightness perturbations | Separates augmentation from the incremental effect of distillation |
| C | Stage 3 `distilled_ft`: B's input augmentation plus a frozen-teacher feature constraint | The combined approach I implemented and evaluated |

I pair the same three training seeds across groups. Recall is reported as mean ± sample standard deviation across seeds, in %. C−A and C−B are paired differences in percentage points (pp); positive values indicate improvement. The standard deviations are not confidence intervals and do not establish statistical significance. I retain the clean condition and every corruption condition, including decreases.

### R@1

| Query condition | A Original augmentation | B Additional augmentation | C Augmentation + distillation | C−A (pp) | C−B (pp) |
|---|---:|---:|---:|---:|---:|
| Clean | 84.84 ± 0.29 | 85.12 ± 0.10 | 84.24 ± 0.10 | -0.60 ± 0.25 | -0.88 ± 0.10 |
| 10% occlusion | 83.31 ± 0.19 | 83.36 ± 0.33 | 82.37 ± 0.16 | -0.93 ± 0.25 | -0.99 ± 0.44 |
| 30% occlusion | 77.27 ± 0.16 | 79.13 ± 0.19 | 78.09 ± 0.33 | +0.82 ± 0.49 | -1.04 ± 0.38 |
| 50% occlusion | 59.97 ± 1.03 | 67.11 ± 0.53 | 68.75 ± 0.25 | +8.79 ± 0.83 | +1.65 ± 0.33 |
| Blur σ=1 | 81.77 ± 0.19 | 83.20 ± 0.33 | 81.82 ± 0.34 | +0.05 ± 0.25 | -1.37 ± 0.41 |
| Blur σ=2 | 69.96 ± 0.25 | 73.64 ± 0.00 | 73.70 ± 0.19 | +3.73 ± 0.10 | +0.05 ± 0.19 |
| Blur σ=3 | 50.41 ± 0.29 | 59.58 ± 0.38 | 61.72 ± 0.34 | +11.31 ± 0.10 | +2.14 ± 0.29 |
| Brightness ×0.50 | 84.18 ± 0.16 | 85.01 ± 0.16 | 83.20 ± 0.16 | -0.99 ± 0.16 | -1.81 ± 0.00 |
| Brightness ×0.75 | 84.68 ± 0.16 | 84.73 ± 0.25 | 83.96 ± 0.41 | -0.71 ± 0.53 | -0.77 ± 0.34 |
| Brightness ×1.25 | 84.29 ± 0.25 | 84.73 ± 0.10 | 83.47 ± 0.41 | -0.82 ± 0.16 | -1.26 ± 0.34 |
| Nine-corruption mean (excluding clean) | 75.09 ± 0.08 | 77.83 ± 0.04 | 77.45 ± 0.18 | +2.36 ± 0.25 | -0.38 ± 0.17 |

### R@5

| Query condition | A Original augmentation | B Additional augmentation | C Augmentation + distillation | C−A (pp) | C−B (pp) |
|---|---:|---:|---:|---:|---:|
| Clean | 92.59 ± 0.00 | 92.97 ± 0.25 | 92.48 ± 0.10 | -0.11 ± 0.10 | -0.49 ± 0.33 |
| 10% occlusion | 91.60 ± 0.16 | 92.64 ± 0.10 | 91.43 ± 0.16 | -0.16 ± 0.33 | -1.21 ± 0.10 |
| 30% occlusion | 89.35 ± 0.19 | 90.06 ± 0.19 | 88.91 ± 0.10 | -0.44 ± 0.10 | -1.15 ± 0.16 |
| 50% occlusion | 81.00 ± 0.50 | 85.50 ± 0.16 | 84.40 ± 0.25 | +3.40 ± 0.34 | -1.10 ± 0.38 |
| Blur σ=1 | 91.65 ± 0.25 | 92.31 ± 0.19 | 91.60 ± 0.44 | -0.05 ± 0.41 | -0.71 ± 0.58 |
| Blur σ=2 | 82.65 ± 0.10 | 85.45 ± 0.34 | 85.78 ± 0.10 | +3.13 ± 0.00 | +0.33 ± 0.29 |
| Blur σ=3 | 68.15 ± 0.67 | 75.73 ± 0.19 | 76.06 ± 0.53 | +7.91 ± 0.86 | +0.33 ± 0.44 |
| Brightness ×0.50 | 92.92 ± 0.16 | 92.97 ± 0.19 | 92.26 ± 0.33 | -0.66 ± 0.16 | -0.71 ± 0.19 |
| Brightness ×0.75 | 92.81 ± 0.19 | 93.57 ± 0.16 | 92.42 ± 0.33 | -0.38 ± 0.19 | -1.15 ± 0.29 |
| Brightness ×1.25 | 92.53 ± 0.10 | 92.97 ± 0.34 | 91.98 ± 0.19 | -0.55 ± 0.10 | -0.99 ± 0.44 |
| Nine-corruption mean (excluding clean) | 86.96 ± 0.05 | 89.02 ± 0.12 | 88.32 ± 0.15 | +1.35 ± 0.17 | -0.71 ± 0.10 |

### R@10

| Query condition | A Original augmentation | B Additional augmentation | C Augmentation + distillation | C−A (pp) | C−B (pp) |
|---|---:|---:|---:|---:|---:|
| Clean | 94.34 ± 0.19 | 94.89 ± 0.00 | 94.40 ± 0.16 | +0.05 ± 0.34 | -0.49 ± 0.16 |
| 10% occlusion | 93.63 ± 0.19 | 94.23 ± 0.16 | 93.85 ± 0.10 | +0.22 ± 0.25 | -0.38 ± 0.19 |
| 30% occlusion | 92.37 ± 0.19 | 92.42 ± 0.00 | 91.60 ± 0.16 | -0.77 ± 0.10 | -0.82 ± 0.16 |
| 50% occlusion | 86.82 ± 0.16 | 88.96 ± 0.29 | 88.85 ± 0.34 | +2.03 ± 0.50 | -0.11 ± 0.38 |
| Blur σ=1 | 93.47 ± 0.10 | 94.01 ± 0.10 | 93.68 ± 0.19 | +0.22 ± 0.10 | -0.33 ± 0.16 |
| Blur σ=2 | 87.31 ± 0.29 | 89.84 ± 0.25 | 88.47 ± 0.16 | +1.15 ± 0.16 | -1.37 ± 0.34 |
| Blur σ=3 | 75.01 ± 0.41 | 80.78 ± 0.19 | 82.98 ± 0.67 | +7.96 ± 1.07 | +2.20 ± 0.85 |
| Brightness ×0.50 | 95.00 ± 0.10 | 95.06 ± 0.16 | 94.67 ± 0.10 | -0.33 ± 0.16 | -0.38 ± 0.19 |
| Brightness ×0.75 | 94.67 ± 0.19 | 95.06 ± 0.00 | 94.67 ± 0.34 | +0.00 ± 0.16 | -0.38 ± 0.34 |
| Brightness ×1.25 | 94.56 ± 0.00 | 94.56 ± 0.00 | 94.62 ± 0.38 | +0.05 ± 0.38 | +0.05 ± 0.38 |
| Nine-corruption mean (excluding clean) | 90.32 ± 0.03 | 91.66 ± 0.02 | 91.49 ± 0.16 | +1.17 ± 0.19 | -0.17 ± 0.14 |

### Per-seed results for the primary 50% occlusion comparison

| Seed | A Recall@1 (%) | B Recall@1 (%) | C Recall@1 (%) | C−A (pp) | C−B (pp) |
|---|---:|---:|---:|---:|---:|
| 190223 | 59.14 | 66.72 | 68.70 | +9.56 | +1.98 |
| 190224 | 59.64 | 66.89 | 68.53 | +8.90 | +1.65 |
| 190225 | 61.12 | 67.71 | 69.03 | +7.91 | +1.32 |

The A/B source summary is `../stage02_augmentation_baseline/outputs/controlled_v1/comparison/comparison.json`; the B/C source summary and per-seed paired differences are in `outputs/c2c_v1/comparison/comparison.json`. I generate these tables from the existing evaluation artifacts after checking both stage audits, the shared evaluation manifest, the common model/data/metric/corruption source hashes, and the paired seeds. The illustrated report for the combined approach and incremental comparison is `outputs/c2c_v1/comparison/report.html`.

## Performance degradation under corruption

I subtract corrupted-image Recall@1 from clean-image Recall@1 for the same model; larger values mean greater degradation. This is a within-model comparison, distinct from the between-group differences above.

| Condition | B degradation (pp) | C degradation (pp) |
|---|---:|---:|
| 50% occlusion | 18.01 | 15.49 |
| Blur σ=3 | 25.54 | 22.52 |

## Teacher, student and training objective

I freeze the official checkpoint as the teacher. Teacher and student receive the same base RandAugment view; I then apply Stage 2's additional occlusion, blur and brightness perturbations only to the student. The teacher view is therefore relatively clear, rather than completely unaugmented. The student's input matches the Stage 2 additional-augmentation group.

I implemented the objective `MultiSimilarity place-matching loss + 1 × mean(1 − cosine(student_feature, teacher_feature))`. Teacher features provide the training targets, and backpropagation updates the student's parameters; the method does not average teacher and student weights.

I verified the full λ=0 control: after 1,500 training steps, all 286 parameter/buffer tensors were exactly equal to those in the corresponding Stage 2 model. The teacher state also remained unchanged in all three final distillation runs.

## How I selected λ

I used 500 GSV places held out from this fine-tuning run. Images from earlier capture months form the gallery; different panoramas from later capture months form the queries. I tuned λ only on this development set. Clean Recall@1 could fall at most 1 percentage point below the additional-augmentation control. Among eligible candidates, I selected the highest nine-corruption mean Recall@1, breaking ties in favour of the smaller λ.

Development-set clean Recall@1 floor: 94.20%.

| λ | Development clean Recall@1 (%) | Development nine-corruption mean Recall@1 (%) | Meets the clean-performance constraint |
|---|---:|---:|---|
| 0.1 | 95.00 | 89.73 | Yes |
| 0.5 | 95.20 | 89.71 | Yes |
| 1 | 95.20 | 89.93 | Yes |

My final selection satisfies the clean-performance constraint. I froze the selection and saved its hash before Stage 3 SPED evaluation.

## Data, compute budget and scope

- I reused 4,000 training places and 34,448 usable images. Each run used 3 epochs and 1,500 steps, with 8 places × 4 views per batch. The final seeds were 190223, 190224 and 190225; the base model, initialization, optimizer, sampling and additional augmentation matched the B control.
- The three λ candidates used 4,500 steps. I reused the selected first seed and trained the other two final seeds for 3,000 steps in total; the full λ=0 check added 1,500 steps. This totals 9,000 new optimization steps. Teacher forward passes and tuning add compute beyond training a single control model.
- SPEDTEST uses the same 607 clean gallery images, 607 query images and fixed corruptions. Stage 2 SPED results were already known, but I did not use Stage 3 SPED scores to select λ.
- The GSV development places are held out from this fine-tuning run; they are not guaranteed to be absent from official pretraining.
- My completed project covers Stages 1–3: reproduction and evaluation, augmentation controls, and the combined approach with ablation comparisons. External MSLS street-scene evaluation, confidence calibration, error-risk estimation and robot deployment are outside the completed scope.

## Using the exported student

I exported `outputs/c2c_v1/deployment/student.ckpt`. Inference requires no teacher: first encode the reference gallery with this student, then compare student descriptors of the query images against that gallery. I fixed the export seed at 190223 in advance, rather than selecting the best seed using SPED scores.

Independent audit: `outputs/c2c_v1/audit.json` (`passed`).
Training and selection records: `outputs/c2c_v1/final_runs.json`, `selection.json`, and `checks/lambda_zero_equivalence.json`.

I implemented paired relatively clear/corrupted inputs, a frozen-teacher global-feature constraint, development-set selection, three-seed comparisons and student export. The MixVPR architecture, official weights and feature-distillation concept come from existing work; my contribution is their combined implementation and controlled evaluation for place recognition under corruption. I report C−A as the combined effect and C−B as the incremental effect of distillation, including decreases. See `SOURCES.md` for code and method attribution.
