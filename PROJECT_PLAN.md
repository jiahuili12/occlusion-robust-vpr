# My Project Scope and Completion Record

**Project experience: September 2025; repository experiment verification: October 2026.** I retain actual execution timestamps and original experiment records separately from the experience label.

I define this project as a completed study of robust offline visual place recognition. I start with official-model reproduction, establish an augmentation baseline, add teacher-feature supervision, and complete controlled evaluation and student export. My current project ends with the three completed stages below.

| Stage directory | Work I completed | Completion evidence |
|---|---|---|
| `stage01_mixvpr_reproduction` | I loaded the official checkpoint and reproduced feature extraction, full-gallery retrieval, and Recall computation. | Complete SPEDTEST results, per-query rankings, and evaluation-correctness checks |
| `stage02_augmentation_baseline` | I compared the original augmentation recipe with additional occlusion, blur, and brightness augmentation. | Matched training budgets, three random seeds, and identical clean and corrupted queries |
| `stage03_feature_distillation` | I implemented feature supervision from a less-corrupted teacher view to a corrupted student view. | Full-budget λ=0 equivalence check, development-set λ selection, three-seed evaluation, teacher-freezing verification, and independent student retrieval |

## How I Define My Contribution

I use the original-recipe fine-tuning arm A as the reference for the overall method and the additional-augmentation arm B as the reference for distillation's incremental effect. The combined method C achieves mean Recall@1 of 68.75% under 50% synthetic occlusion, compared with 59.97% for A: an improvement of **8.79 percentage points**. I describe this as the combined gain from augmentation and feature distillation.

I retain clean-query results, all nine corruption conditions, standard deviations across seeds, and the C−B comparison, so the overall gain is not attributed entirely to distillation. Full results appear in [my results overview](RESULTS.md) and [the Stage 3 results](stage03_feature_distillation/RESULTS.md).

## Experimental Conditions I Fixed

- I use 4,000 GSV training places and 34,448 available images, sampling 8 places per batch and 4 images per place. Each final model trains for 3 epochs and 1,500 steps.
- I reserve another 500 places for development. In Stage 3, I use earlier-month reference images and later-month queries from each place to select λ.
- I retain ResNet50 + MixVPR and the MultiSimilarity loss/miner, fixing initialization, early-layer and BatchNorm freezing, the optimizer, and seeds 190223 / 190224 / 190225.
- I compare all models on the same 607 reference images, 607 query images, and ground truth, with fixed query corruptions.
- I select λ=1 on the GSV development set before evaluating Stage 3 on SPEDTEST. I had already observed Stage 2 SPED results, but did not use them in this λ-selection rule.
- I retain models, configurations, logs, source code, and file hashes, and verify that the exported student retrieves independently without loading the teacher.

## Outside My Completed Scope

I exclude the previously considered Stage 4 hard-negative analysis and Stage 5 match-risk calibration from this delivery; they are not pending completion tasks. External street-scene validation on MSLS and real-robot navigation are also outside the current scope.

My GSV development places are excluded from this fine-tuning, but may have appeared in official pretraining. The synthetic-corruption macro average refers only to the nine fixed conditions. Standard deviations across three training seeds are not confidence intervals for performance in all real-world scenes. Matching optimizer steps controls the update budget; teacher inference and λ tuning still require additional compute.

## Reproduction Entry Points I Retain

I organize each stage's code, configurations, and local artifacts in a separate directory. I retain [my run guide](RUN_GUIDE.md), each stage's `SOURCES.md`, and original audit records to support checks of the methods, attribution, and results. The repository includes selected small reports; complete data and model artifacts remain local and are required for evaluation or audit reruns.
