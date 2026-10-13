# From the augmentation baseline to completed feature distillation

Project experience: September 2025; repository experiment verification: October 2026.

I completed Stage 3, including paired inputs, a frozen teacher, distillation training, development-set selection, and independent result verification. I retained this file's original path so existing links remain valid; it now documents the completed transition. The project concludes with Stages 1–3, without proceeding to Stages 4/5.

My final method combines **extra augmentation + feature distillation**. Under 50% rectangular occlusion on SPED, I improved Recall@1 from **59.97%** with original-augmentation fine-tuning to **68.75%** with the combined method: **+8.79 percentage points**, computed from unrounded means. Extra augmentation contributes **7.14 percentage points**, with distillation adding **1.65 percentage points** over extra augmentation alone. See [Stage 3 RESULTS.md](../stage03_feature_distillation/RESULTS.md) for the complete results and limitations.

## Materials I reused from Stage 2

1. **Fixed training and development manifests:** I reused 4,000 training places, 34,448 available images, and 500 development places excluded from this fine-tuning. I retained place IDs, image paths, cities, split seeds, and sources. The GSV-Cities development places may have appeared in official pretraining, so I describe them only as held out from this fine-tuning.
2. **Traceable checkpoints:** I retained the official starting point and both fine-tuning groups, with final checkpoints, configurations, and logs for every seed.
3. **Fixed evaluation inputs:** I reused clean queries and fixed occlusion, blur, and brightness corruptions. Models share perturbation positions, strengths, and seeds, and the gallery stays clean. Each condition uses all 607 queries and 607 reference images.
4. **An augmentation control with equal training steps:** I used extra-augmentation fine-tuning to isolate the incremental effect of distillation, and original-augmentation fine-tuning to measure the combined method's overall effect.

## Teacher, student, and training objective

- **Teacher:** I used the fixed official MixVPR checkpoint in `eval()` mode, froze parameters and BatchNorm statistics, and extracted 4096-dimensional descriptors with no-gradient FP32 forward passes.
- **Student:** I used the same network and official initialization, with a corrupted view of the same training image.
- **Paired inputs:** I first applied the same base RandAugment to both views, then added the Stage 2 occlusion, blur, and brightness perturbations only to the student. The teacher sees a relatively cleaner corresponding view that still includes base augmentation.
- **Place supervision:** I retained MultiSimilarity loss, within-batch positive/negative place relationships, and the original miner.
- **Feature supervision:** I added cosine distance between globally normalized descriptors to the place loss. The final objective was `L_MultiSimilarity + 1 × mean(1 − cosine(student_descriptor, teacher_descriptor))`. Backpropagation updated only the student.
- **Comparison constraints:** I kept student augmentation, sampling, initialization, optimizer, and training steps identical to the Stage 2 extra-augmentation group, adding only the distillation term.

I completed a 1,500-step equivalence check with `λ=0`. All **286 parameter/buffer tensors** in the trained student were exactly equal to the corresponding Stage 2 model. The teacher state remained unchanged in all three final distillation runs.

## How I selected λ

For each of the 500 development places, I selected an earlier capture month for the gallery and a later capture from a different panorama for the query, retaining the manifests and matches. All candidates shared the same clean and corrupted development queries.

I specified the selection rule in advance: clean Recall@1 could be at most 1 percentage point below the extra-augmentation development baseline; among eligible candidates, select the highest mean Recall@1 over nine corruptions, breaking ties in favor of smaller λ. All candidates, `0.1 / 0.5 / 1.0`, met the clean-performance constraint. I selected **λ=1** and locked the result and hashes before Stage 3 SPED evaluation. Stage 2 SPED results were already known, but I did not use them for this λ selection.

## Training budget and export

I retained 3 epochs, 1,500 steps per model, and batches of 8 places × 4 views. The final seeds were `190223 / 190224 / 190225`. The three λ candidates required 4,500 steps. Reusing the selected first seed, I trained the remaining two seeds for 3,000 steps, and the λ=0 check required 1,500 steps. Stage 3 therefore used **9,000 new optimization steps**. Teacher forward passes and development-set selection added computation.

I exported the student with the preselected seed 190223, without choosing a seed from SPED scores. Retrieval uses only the student, query images, and a reference gallery re-encoded with that same student. It does not require the teacher. Commands and paths are in the [Stage 3 README](../stage03_feature_distillation/README.md).

## Gains and limitations I retain

My main result is the combined method's **+8.79 percentage points** over original-augmentation fine-tuning under 50% occlusion on SPED. I separately report the incremental effects of distillation over extra augmentation: **+1.65** under 50% occlusion, **+2.14** under strong blur at σ=3, **−0.88** on clean images, and **−0.38** for the nine-corruption average, all in percentage points. I therefore limit the distillation claim to gains under some severe corruptions in this experiment, while preserving the regressions elsewhere.

I report three-seed means and sample standard deviations to describe training randomness, without claiming statistical significance. Recall is a retrieval hit rate, not the probability that a particular match is correct. I did not perform full paper retraining, external MSLS evaluation, risk estimation, probability calibration, or physical robot deployment.

My contribution is the implementation and controlled verification of an extra-augmentation and feature-distillation pipeline for MixVPR. Feature distillation is an existing method, and the network architecture remains the original authors' design. See [Stage 3 SOURCES.md](../stage03_feature_distillation/SOURCES.md) for attribution.
