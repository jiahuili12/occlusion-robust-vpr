# Occlusion-Robust Visual Place Recognition

**Project experience: September 2025; repository experiment verification: October 2026.** I keep the experience label separate from the actual execution dates recorded in this repository.

I study visual place recognition under occlusion, blur, and illumination changes. Starting from the public ResNet50 + MixVPR model, I reproduced the official checkpoint, established controlled augmentation baselines, and implemented feature distillation from a less-corrupted teacher view to a corrupted student view. I completed training, independent evaluation, and offline retrieval with the exported student model.

**My main result: combining additional data augmentation with feature distillation increased Recall@1 under 50% synthetic occlusion on SPEDTEST from 59.97% for the original-recipe fine-tuning control to 68.75%, a gain of 8.79 percentage points.** I compare means across three training seeds and compute differences from unrounded metrics. This gain measures the combined method.

## My Method and Controls

I initialize all three arms from the same official weights and match the training data, sampling, and optimizer-step budget for each final model:

| Arm | Training input I use | Objective I optimize |
|---|---|---|
| A: original-recipe fine-tuning | Base RandAugment | Place-matching loss |
| B: additional augmentation | RandAugment plus occlusion, blur, and brightness changes | Place-matching loss |
| C: combined method | The same corrupted inputs as B | Place-matching loss plus feature supervision from a frozen teacher |

I feed the teacher the same image after base RandAugment but before the additional targeted corruption. The teacher retains the official weights and remains frozen. I train the student to match places from corrupted images while approaching the teacher's 4096-dimensional descriptor. I select the distillation strength only on the GSV development set, fixing λ=1. At retrieval time, I encode both queries and reference images with the same student weights, without loading the teacher.

## My Results

The table reports mean SPEDTEST Recall@1 (%) across three seeds. I use C−A for the combined method's total gain and C−B for the incremental effect of distillation beyond additional augmentation.

| Query condition | A: original recipe | B: extra augmentation | C: combined method | C−A (pp) |
|---|---:|---:|---:|---:|
| Clean | 84.84 | 85.12 | 84.24 | −0.60 |
| 50% occlusion | 59.97 | 67.11 | 68.75 | **+8.79** |
| Severe blur, σ=3 | 50.41 | 59.58 | 61.72 | +11.31 |
| Nine-corruption macro average | 75.09 | 77.83 | 77.45 | +2.36 |

Under 50% occlusion, I observe an additional 1.65 pp improvement over B; the nine-corruption macro average decreases by 0.38 pp relative to B. I therefore report the combined method's improvement over A while retaining the trade-offs across conditions.

- [My project results](RESULTS.md)
- [Complete results and standard deviations](stage03_feature_distillation/RESULTS.md)
- [Download the complete HTML report and open it locally](stage03_feature_distillation/outputs/c2c_v1/comparison/report.html) — GitHub displays HTML source rather than rendering this report.

## The Three Stages I Completed

| Stage | My work | Evidence |
|---|---|---|
| [Stage 1](stage01_mixvpr_reproduction/README.md) | I reproduced feature extraction and full-gallery retrieval with the official checkpoint. | [Results](stage01_mixvpr_reproduction/RESULTS.md) |
| [Stage 2](stage02_augmentation_baseline/README.md) | I established fixed data splits and a controlled comparison of the original recipe with additional augmentation. | [Results](stage02_augmentation_baseline/RESULTS.md) |
| [Stage 3](stage03_feature_distillation/README.md) | I implemented paired-view distillation, development-set selection, three-seed evaluation, and student export. | [Results](stage03_feature_distillation/RESULTS.md) |

I define the completed project by these three stages. Hard-negative analysis, prediction-risk calibration, and real-robot navigation are outside this scope, as recorded in [my project scope and completion record](PROJECT_PLAN.md).

## My Data and Verification

I use 4,000 GSV-Cities training places with 34,448 available images, fine-tuning each final model for 3 epochs and 1,500 steps. I reserve another 500 places for local development. On SPEDTEST, I evaluate 607 clean reference images and 607 query images under the clean condition and nine fixed synthetic corruptions.

I verified that the full-budget λ=0 control reproduces arm B's training behavior, and independently checked saved predictions, training budgets, and the frozen teacher state. The GSV development places are held out from this fine-tuning, but may have appeared in official pretraining. Matched optimizer-step budgets do not imply equal total compute: teacher inference and λ selection add cost. These results concern controlled fine-tuning on a fixed subset and offline place retrieval, rather than full-scale paper retraining or robot navigation.

## Running and Sharing My Work

I provide a project-local `.venv` setup and VS Code tasks. Existing results can be read without retraining; [my run guide](RUN_GUIDE.md) explains setup, reproduction, and document refresh. The `Project: refresh descriptions and results` task rebuilds the first-person summary and HTML presentation from the saved artifacts.

I keep selected small reports in the repository. Datasets, model weights, feature arrays, and `.venv` remain local. A fresh checkout is sufficient to read the published summaries, but evaluation and audit commands require the complete local artifacts. See the [GitHub publishing guide](GITHUB_GUIDE.md) for the publication layout and exclusions.

I build on the public [MixVPR](https://github.com/amaralibey/MixVPR) architecture and weights and use [GSV-Cities](https://github.com/amaralibey/gsv-cities) and SPEDTEST data. My work focuses on controlled experiments, corruption training, paired-feature constraints, evaluation, and reproducibility tools. I credit the original model and dataset authors in each stage's `SOURCES.md`.
